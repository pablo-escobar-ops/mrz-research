import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from mrz.detect.train import DetTrainConfig
from mrz.ocr.train import OcrTrainConfig
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.pipeline import MrzPipeline
from mrz.private.cli import OnPremConfig
from mrz.private.intake import PrivateSample
from mrz.private.localize import (
    LocalizeConfig,
    crop_records,
    detector_records,
    localization_report,
    localize_sample,
    read_localization,
    write_localization,
)
from mrz.utils.config import load_config
from mrz.utils.provenance import git_info
from pipeline_fakes import BLOCK, VALID, FakeDetector, ScriptedRecognizer, page

REPO = Path(__file__).resolve().parents[2]
GARBAGE = ("XXXX", "YYYY")


def sample(quad: bool = False) -> PrivateSample:
    corners = tuple((float(x), float(y)) for x, y in BLOCK) if quad else None
    return PrivateSample(
        sample_id="s1",
        image_path="a.jpg",
        image_width=900,
        image_height=240,
        doc_key="d1",
        texts=VALID,
        mrz_format="TD3",
        checks_ok=True,
        capture="photo",
        mrz_quad=corners,  # type: ignore[arg-type]
        split="train",
    )


def pipeline(texts: list[str]) -> tuple[MrzPipeline, ScriptedRecognizer]:
    recognizer = ScriptedRecognizer(texts)
    return MrzPipeline(FakeDetector(), recognizer, PipelineConfig(workers=1)), recognizer


def test_annotated_sample_is_split_without_ocr() -> None:
    p, recognizer = pipeline([])
    out = localize_sample(sample(quad=True), page(), p, LocalizeConfig())
    assert out.localization == "annotated" and out.align_cer is None
    assert len(out.record.lines) == 2 and not recognizer.batches
    assert out.record.sensitivity == "private" and out.record.dataset == "private"
    centres = [np.mean(np.asarray(line.quad), axis=0)[1] for line in out.record.lines]
    assert centres[0] < centres[1]  # top line first


def test_aligned_sample_keeps_the_candidate_matching_the_known_text() -> None:
    # One OCR batch reads all candidates: quad, quad_180, rotated, rotated_180 (2 lines each).
    p, recognizer = pipeline([*GARBAGE, *GARBAGE, *VALID, *GARBAGE])
    out = localize_sample(sample(), page(), p, LocalizeConfig())
    assert out.localization == "aligned" and out.align_cer == 0.0
    assert [b[0] for b in recognizer.batches] == [8]
    np.testing.assert_allclose(np.asarray(out.record.mrz_quad), BLOCK, atol=5.0)


def test_unalignable_sample_fails_but_keeps_its_text() -> None:
    p, _ = pipeline([*GARBAGE] * 4)
    out = localize_sample(sample(), page(), p, LocalizeConfig())
    assert out.localization == "failed" and out.align_cer is not None and out.align_cer > 0.25
    assert out.record.texts == list(VALID) and not out.record.flags.any_line_cut
    report = localization_report([out])
    assert report["by_split"] == {"train": {"failed": 1}}
    assert report["failed_by_reason"] == {"best reading too far from the label (CER > 0.25)": 1}
    assert crop_records([out]) == [] and detector_records([out]) == []
    # The rejected candidate and what the baseline read there are kept for the gallery.
    assert out.block is not None and len(out.line_quads) == 2 and out.reading == GARBAGE


def test_localization_rows_feed_the_example_gallery(tmp_path: Path) -> None:
    import cv2

    p, _ = pipeline([*GARBAGE, *GARBAGE, *VALID, *GARBAGE])
    aligned = localize_sample(sample(), page(), p, LocalizeConfig())
    annotated = localize_sample(sample(quad=True), page(), p, LocalizeConfig())
    assert aligned.reading == VALID and annotated.block is not None and not annotated.reading
    failed, _ = pipeline([*GARBAGE] * 4)
    items = [aligned, annotated, localize_sample(sample(), page(), failed, LocalizeConfig())]
    write_localization(items, tmp_path / "loc.jsonl")
    rows = read_localization(tmp_path / "loc.jsonl")
    assert [r["localization"] for r in rows] == ["aligned", "annotated", "failed"]
    assert rows[0]["texts"] == list(VALID) and rows[2]["reason"].startswith("best reading")

    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from mrz.private import plots

    cv2.imwrite(str(tmp_path / "a.jpg"), cv2.cvtColor(page(), cv2.COLOR_RGB2BGR))
    for outcome, panels in (("success", 2), ("failed", 1)):
        fig = plots.localization_gallery(rows, tmp_path, outcome, n=5)
        assert len(fig.axes) == 3 * panels  # image, zoom, text per example
    assert plots.localization_gallery(rows[:1], tmp_path, "failed") is not None  # none: empty


def test_shipped_private_configs_validate() -> None:
    cfg = load_config(REPO / "configs/private/onprem.yaml", OnPremConfig)
    assert cfg.intake.train_fraction == 0.70 and cfg.localize.max_align_cer == 0.25
    ocr = load_config(REPO / "configs/private/ocr_finetune.yaml", OcrTrainConfig)
    assert [s.dataset for s in ocr.data.train] == ["private"] and ocr.data.synth_fraction == 0
    assert [s.dataset for s in ocr.data.val] == ["private"]  # the MIDV-2020 val is replaced
    det = load_config(REPO / "configs/private/det_finetune.yaml", DetTrainConfig)
    assert det.init_checkpoint is not None and [s.dataset for s in det.data.val] == ["private"]


@pytest.mark.slow
def test_bundle_build_verify_and_tamper(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from mrz.bundle import build_bundle, verify_bundle

    if git_info(REPO)["sha"] is None:
        pytest.skip("not a git checkout")
    models = {}
    for key in ("ocr", "detector"):
        path = tmp_path / "runs" / f"run_{key}" / "checkpoints" / "best.pt"
        path.parent.mkdir(parents=True)
        torch.save(
            {"model": {"w": torch.zeros(2)}, "config": {"k": key}, "optimizer": {"big": 1}}, path
        )
        models[key] = path
    zip_path = build_bundle(tmp_path / "dist", models, repo=REPO, allow_dirty=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp_path / "x")
    root = tmp_path / "x" / zip_path.stem
    assert verify_bundle(root) == []
    manifest = json.loads((root / "BUNDLE_MANIFEST.json").read_text())
    assert manifest["models"]["ocr"]["run"] == "run_ocr"
    stripped = torch.load(root / "models" / "ocr_baseline.pt", weights_only=False)
    assert set(stripped) == {"model", "config", "provenance"}  # no optimizer state
    assert (
        (root / "templates" / "private_dataset_template.csv")
        .read_text()
        .startswith("image_path,doc_id")
    )
    assert git_info(root) == {"sha": manifest["git"]["sha"], "dirty": False, "source": "bundle"}
    (root / "src" / "mrz" / "__init__.py").write_text("# tampered\n")
    assert verify_bundle(root) == ["changed: src/mrz/__init__.py"]
    assert git_info(root)["dirty"] is True
