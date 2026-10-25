"""End-to-end smoke test of an OCR training stage on CPU (tiny data, few steps)."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch.utils.tensorboard")

import mrz.ocr.train as train_module  # noqa: E402
from mrz.data.manifest import write_manifest  # noqa: E402
from mrz.ocr.crops import build_crop_cache  # noqa: E402
from mrz.ocr.evaluate import evaluate_checkpoint  # noqa: E402
from mrz.ocr.model import OcrModelConfig, build_model  # noqa: E402
from mrz.ocr.train import CropSource, OcrDataConfig, OcrTrainConfig, TrainPaths, train  # noqa: E402
from mrz.utils.checkpoint import load_checkpoint  # noqa: E402

pytestmark = pytest.mark.slow

_FONTS = Path(__file__).parents[2] / "data" / "fonts"


def _config(init_checkpoint: Path, max_steps: int, synth_fraction: float) -> OcrTrainConfig:
    return OcrTrainConfig(
        name="smoke",
        model=OcrModelConfig(variant="tiny"),
        input_width=512,
        init={"checkpoint": str(init_checkpoint)},
        data=OcrDataConfig(
            synth_fraction=synth_fraction,
            train=(CropSource(dataset="midv2020"),),
            val=(CropSource(dataset="midv2020", max_samples=4),),
            synth_workers=0,
            real_workers=0,
        ),
        batch_size=2,
        max_steps=max_steps,
        eval_every=2,
        checkpoint_every=1,
        log_every=1,
        eval_batch_size=4,
        amp=False,
    )


@pytest.mark.parametrize("with_synth", [False, True])
def test_train_and_resume(tmp_path, write_record, monkeypatch, with_synth: bool) -> None:  # type: ignore[no-untyped-def]
    if with_synth and not list(_FONTS.glob("ocrb*.otf")):
        pytest.skip(f"OCR-B fonts not found in {_FONTS}")
    records = [write_record(tmp_path, f"f{i}", i) for i in range(3)]
    build_crop_cache(records, tmp_path / "raw", tmp_path / "crops" / "midv2020")
    init = tmp_path / "init.pt"
    torch.save({"model": build_model(OcrModelConfig()).state_dict()}, init)
    paths = TrainPaths(
        runs_root=tmp_path / "runs",
        crops_root=tmp_path / "crops",
        fonts_dir=_FONTS,
        weights_dir=tmp_path / "weights",
    )
    synth_fraction = 0.5 if with_synth else 0.0

    config = _config(init, max_steps=4, synth_fraction=synth_fraction)

    # First session: the "runtime disconnects" after 3 optimizer steps.
    original = train_module._batches

    def disconnecting(*args, **kwargs):  # type: ignore[no-untyped-def]
        for i, batch in enumerate(original(*args, **kwargs)):
            if i == 3:
                raise ConnectionError("simulated Colab disconnect")
            yield batch

    monkeypatch.setattr(train_module, "_batches", disconnecting)
    with pytest.raises(ConnectionError):
        train(config, paths)
    monkeypatch.setattr(train_module, "_batches", original)
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert load_checkpoint(run_dir / "checkpoints" / "last.pt")["step"] == 3

    # Second session: same config resumes from the last checkpoint and finishes.
    run = train(config, paths)
    assert run.root == run_dir
    assert load_checkpoint(run.last_checkpoint)["step"] == 4
    assert run.best_checkpoint.is_file()
    assert (run.root / "val_predictions.jsonl").is_file()
    assert (run.root / "metrics.json").is_file()

    write_manifest(records, tmp_path / "manifests" / "midv2020.jsonl")
    results = evaluate_checkpoint(
        run.best_checkpoint, ["midv2020"], tmp_path / "crops", run.root, tmp_path / "manifests"
    )
    assert results["midv2020"].metrics.n_lines == 6
    assert results["midv2020"].metrics.n_documents == 3
    assert [d.doc_id for d in results["midv2020"].per_document] == ["doc1"]
    assert results["midv2020_full_page"].metrics.n_lines == 6  # every test document is in frame
    assert (run.root / "test_midv2020.json").is_file()
    assert (run.root / "test_midv2020_full_page.json").is_file()


def test_early_stopping_and_schedule_guard(tmp_path, write_record, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from mrz.eval.text_metrics import summarize

    records = [write_record(tmp_path, f"f{i}", i) for i in range(2)]
    build_crop_cache(records, tmp_path / "raw", tmp_path / "crops" / "midv2020")
    init = tmp_path / "init.pt"
    torch.save({"model": build_model(OcrModelConfig()).state_dict()}, init)
    paths = TrainPaths(tmp_path / "runs", tmp_path / "crops", _FONTS, tmp_path / "weights")
    # Validation never improves after the zero-shot point.
    flat = summarize([["P<UTO"]], [["P<UTO"]])
    monkeypatch.setattr(train_module, "evaluate_crops", lambda *a, **k: (flat, []))
    config = _config(init, max_steps=10, synth_fraction=0.0).model_copy(
        update={"eval_every": 1, "checkpoint_every": 100, "patience": 2}
    )

    run = train(config, paths)
    state = load_checkpoint(run.last_checkpoint)
    assert state["step"] == 2 and state["stopped"]  # step 0 is the best; steps 1, 2 are stale
    assert train(config, paths).root == run.root  # a stopped run stays stopped
    assert load_checkpoint(run.last_checkpoint)["step"] == 2

    with pytest.raises(ValueError, match="max_steps"):
        train(config.model_copy(update={"max_steps": 20}), paths)
    fresh = train(config.model_copy(update={"max_steps": 20}), paths, resume=False)
    assert fresh.root != run.root
