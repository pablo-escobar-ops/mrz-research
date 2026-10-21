"""End-to-end smoke test of detector training on CPU (tiny data, few steps)."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch.utils.tensorboard")
pytest.importorskip("segmentation_models_pytorch")

import mrz.detect.train as train_module  # noqa: E402
from mrz.detect.cache import build_det_cache  # noqa: E402
from mrz.detect.evaluate import evaluate_checkpoint, read_predictions  # noqa: E402
from mrz.detect.model import DetModelConfig  # noqa: E402
from mrz.detect.train import (  # noqa: E402
    DetDataConfig,
    DetSource,
    DetTrainConfig,
    DetTrainPaths,
    steps_per_epoch,
    train,
)
from mrz.utils.checkpoint import load_checkpoint  # noqa: E402

pytestmark = pytest.mark.slow


def _config() -> DetTrainConfig:
    return DetTrainConfig(
        name="smoke",
        model=DetModelConfig(arch="mnv3_unet", input_size=64, pretrained=False),
        data=DetDataConfig(
            train=(DetSource(dataset="midv2020", splits=("train",)),),
            val=(DetSource(dataset="midv2020", splits=("val",)),),
            workers=0,
        ),
        batch_size=2,
        epochs=2,
        checkpoint_every=1,
        log_every=1,
        eval_batch_size=2,
        amp=False,
    )


def test_train_resume_and_evaluate(tmp_path, write_record, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    records = [write_record(tmp_path, f"f{i}", i) for i in range(6)]
    records = [
        r.model_copy(update={"split": "val" if i < 2 else "train"}) for i, r in enumerate(records)
    ]
    build_det_cache(records, tmp_path / "raw", tmp_path / "cache" / "midv2020")
    paths = DetTrainPaths(runs_root=tmp_path / "runs", cache_root=tmp_path / "cache")
    config = _config()
    assert steps_per_epoch(4, config) == 2  # 4 train images, batch 2 -> 4 steps in 2 epochs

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
    assert (run_dir / "checkpoints" / "best.pt").is_file()  # validated after epoch 1

    # Second session: same config resumes from the last checkpoint and finishes.
    run = train(config, paths)
    assert run.root == run_dir
    assert load_checkpoint(run.last_checkpoint)["step"] == 4
    metrics = json.loads((run.root / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["last"]["epoch"] == 2
    assert (run.root / "val_predictions.jsonl").is_file()

    results = evaluate_checkpoint(run.best_checkpoint, ["midv2020"], tmp_path / "cache", run.root)
    assert results["midv2020"].n_images == 6
    assert 0.0 <= results["midv2020"].miou <= 1.0
    preds = read_predictions(run.root / "test_midv2020_predictions.jsonl")
    assert [p.image_id for p in preds] == [f"f{i}" for i in range(6)]
    assert sum(p.iou for p in preds) / 6 == pytest.approx(results["midv2020"].miou)

    with pytest.raises(ValueError, match="epochs"):
        train(config.model_copy(update={"epochs": 3}), paths)
