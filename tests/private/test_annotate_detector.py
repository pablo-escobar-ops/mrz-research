from pathlib import Path

import pytest

from mrz.private.annotator import AnnotateConfig
from mrz.private.cli import (
    Layout,
    ModelsConfig,
    OnPremConfig,
    _run_name,
    annotate_detector,
)
from mrz.utils.config import load_config

REPO = Path(__file__).resolve().parents[2]


def make(tmp_path: Path, detector: str) -> tuple[OnPremConfig, Layout]:
    cfg = OnPremConfig(
        dataset_csv=tmp_path / "d.csv",
        images_root=tmp_path,
        workdir=tmp_path / "work",
        models=ModelsConfig(ocr=Path("o.pt"), detector=Path("baseline.pt")),
        annotate=AnnotateConfig(detector=detector),
    )
    return cfg, Layout(cfg.workdir)


def finetuned_run(cfg: OnPremConfig, lay: Layout) -> Path:
    pytest.importorskip("torch")
    from mrz.detect.train import DetTrainConfig

    name = _run_name(load_config(cfg.detector_finetune_config, DetTrainConfig).name, cfg)
    best = lay.runs / f"20261104-100000_{name}_nogit" / "checkpoints" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"x")
    return best


def test_baseline_is_the_default_and_uses_the_shipped_detector(tmp_path: Path) -> None:
    assert AnnotateConfig().detector == "baseline"
    cfg, lay = make(tmp_path, "baseline")
    assert annotate_detector(cfg, lay) == Path("baseline.pt")


def test_finetuned_uses_the_best_run_and_never_changes_the_baseline(tmp_path: Path) -> None:
    cfg, lay = make(tmp_path, "finetuned")
    with pytest.raises(FileNotFoundError, match="finetune-det"):
        annotate_detector(cfg, lay)  # nothing trained yet: no silent fallback
    best = finetuned_run(cfg, lay)
    assert annotate_detector(cfg, lay) == best
    assert cfg.models.detector == Path("baseline.pt")  # prepare / benchmark keep the baseline


def test_a_checkpoint_path_is_resolved_against_the_runs_folder(tmp_path: Path) -> None:
    cfg, lay = make(tmp_path, "mine/best.pt")
    with pytest.raises(FileNotFoundError):
        annotate_detector(cfg, lay)
    target = lay.runs / "mine" / "best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    assert annotate_detector(cfg, lay) == target


def test_shipped_config_selects_the_baseline() -> None:
    cfg = load_config(REPO / "configs/private/onprem.yaml", OnPremConfig)
    assert cfg.annotate.detector == "baseline"
