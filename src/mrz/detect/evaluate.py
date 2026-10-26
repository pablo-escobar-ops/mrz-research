"""Detector evaluation (paper, Sec. II-F: mIoU at threshold 0.5, oriented-box object P/R/F1).

The predicted probability map is mapped from the letterboxed input back to the image
(``mrz.detect.preprocess.to_source``), thresholded and compared with the ground-truth mask
rasterised from the MRZ quad. Images are the cached ones (longer side ``max_side``), so IoU is
measured at cache resolution rather than at the full camera resolution (DEVIATIONS #17).

Per-image IoUs are written next to the metrics: the paired Wilcoxon test between the two
candidates (Phase 8) needs them.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader

from mrz.detect.cache import read_index, select_samples
from mrz.detect.data import DetDataset, gt_mask
from mrz.detect.preprocess import fit, to_source
from mrz.eval.seg_metrics import (
    DetectionMetrics,
    detection_metrics,
    mask_iou,
    oriented_box_from_mask,
)
from mrz.utils.logging import get_logger
from mrz.utils.progress import track
from mrz.utils.provenance import fingerprint, git_info
from mrz.utils.training import worker_init

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class DetPrediction:
    """Evaluation result for one image (public data only)."""

    image_id: str
    doc_id: str
    capture: str
    iou: float
    pred_box: list[list[float]] | None  # oriented box of the largest predicted component
    gt_box: list[list[float]] | None


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    amp: bool = True,
    desc: str = "predict",
) -> Iterator[tuple[int, npt.NDArray[np.float32]]]:
    """Yield ``(index, (S, S) probability map)`` per item (model in eval mode meanwhile)."""
    was_training = model.training
    model.eval()
    use_amp = amp and device.type == "cuda"
    try:
        for images, _masks, indices in track(loader, desc, total=len(loader), unit="batch"):
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images.to(device, non_blocking=True).float())
            probs = logits.float().sigmoid()[:, 0].cpu().numpy()
            yield from zip(indices.tolist(), probs, strict=True)
    finally:
        model.train(was_training)


def _box(mask: npt.NDArray[np.bool_]) -> list[list[float]] | None:
    box = oriented_box_from_mask(mask)
    return None if box is None else box.round(2).tolist()


def evaluate_samples(
    model: torch.nn.Module,
    dataset: DetDataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 2,
    amp: bool = True,
    threshold: float = 0.5,
    desc: str = "eval",
) -> tuple[DetectionMetrics, list[DetPrediction]]:
    """Run ``model`` over an (unaugmented) dataset and compute detection metrics."""
    if dataset.augment is not None:
        raise ValueError("evaluate on an unaugmented dataset")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_init,
        pin_memory=device.type == "cuda",
    )
    preds: list[DetPrediction] = []
    for index, prob in predict_probs(model, loader, device, amp, desc):
        sample = dataset.samples[index]
        pred = to_source(prob, fit(sample.width, sample.height, dataset.size)) >= threshold
        gt = gt_mask(sample)
        preds.append(
            DetPrediction(
                image_id=sample.image_id,
                doc_id=sample.doc_id,
                capture=sample.capture,
                iou=mask_iou(pred, gt),
                pred_box=_box(pred),
                gt_box=_box(gt),
            )
        )
    metrics = detection_metrics(
        [p.iou for p in preds],
        [None if p.pred_box is None else np.asarray(p.pred_box, np.float32) for p in preds],
        [None if p.gt_box is None else np.asarray(p.gt_box, np.float32) for p in preds],
    )
    return metrics, preds


def write_predictions(predictions: Sequence[DetPrediction], path: Path) -> None:
    """Per-image results as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in predictions:
            fh.write(json.dumps(asdict(p)) + "\n")


def read_predictions(path: Path) -> list[DetPrediction]:
    """Read a ``write_predictions`` file (same order as the evaluated samples)."""
    with path.open(encoding="utf-8") as fh:
        return [DetPrediction(**json.loads(line)) for line in fh if line.strip()]


def load_detector(
    checkpoint: Path, device: torch.device | None = None
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild a detector from a training checkpoint (no pretrained download).

    Returns:
        The model on ``device`` (default: best available), in eval mode, and the run config.
    """
    from mrz.detect.model import DetModelConfig, build_detector
    from mrz.utils.checkpoint import load_checkpoint
    from mrz.utils.device import get_device

    state = load_checkpoint(checkpoint)
    config: dict[str, Any] = state["config"]
    model_cfg = DetModelConfig.model_validate({**config["model"], "pretrained": False})
    model = build_detector(model_cfg)
    model.load_state_dict(state["model"])
    return model.to(device or get_device()).eval(), config


def evaluate_checkpoint(
    checkpoint: Path,
    datasets: Sequence[str],
    cache_root: Path,
    out_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
) -> dict[str, DetectionMetrics]:
    """Evaluate a detector checkpoint on every detection-usable image of each test dataset.

    Writes ``<out_dir>/test_<dataset>.json`` (metrics) and ``test_<dataset>_predictions.jsonl``.
    """
    model, config = load_detector(checkpoint)
    device = next(model.parameters()).device
    size = config["model"]["input_size"]
    results: dict[str, DetectionMetrics] = {}
    for name in datasets:
        cache_dir = cache_root / name
        samples = select_samples(read_index(cache_dir))
        dataset = DetDataset(samples, {name: cache_dir}, size)
        metrics, preds = evaluate_samples(
            model,
            dataset,
            device,
            batch_size,
            num_workers,
            threshold=config["threshold"],
            desc=f"test {name}",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        inputs = {
            "checkpoint": fingerprint(checkpoint),
            "cache_index": fingerprint(cache_dir / "index.jsonl"),
            "cache_provenance": fingerprint(cache_dir / "index.jsonl.provenance.json"),
            "git": git_info(),
        }
        payload = {"checkpoint": str(checkpoint), "inputs": inputs, **asdict(metrics)}
        (out_dir / f"test_{name}.json").write_text(json.dumps(payload, indent=2), "utf-8")
        write_predictions(preds, out_dir / f"test_{name}_predictions.jsonl")
        logger.info(
            "%s: mIoU %.4f (std %.4f), object F1 %.4f (P %.4f, R %.4f) on %d images",
            name,
            metrics.miou,
            metrics.miou_std,
            metrics.f1,
            metrics.precision,
            metrics.recall,
            metrics.n_images,
        )
        results[name] = metrics
    return results
