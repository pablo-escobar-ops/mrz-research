"""OCR evaluation on ground-truth line crops (paper, Sec. II-F: CER, PCR, line accuracy).

Lines are grouped back into their image (ordered by line index), so ``full_mrz_accuracy`` is
the share of images whose cached lines are all read exactly. Corpus-level CER, PCR and line
accuracy do not depend on the grouping.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mrz.eval.text_metrics import TextMetrics, summarize
from mrz.ocr.augment import WindowConfig
from mrz.ocr.codec import CtcCodec, Decoded
from mrz.ocr.crops import LineCrop, read_index, select_crops
from mrz.ocr.data import Collate, CropDataset, worker_init
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CropPrediction:
    """Prediction for one cached line crop."""

    crop_id: str
    image_id: str
    line_index: int
    text: str
    prediction: str
    confidence: float


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    codec: CtcCodec,
    amp: bool = True,
    desc: str = "predict",
) -> list[Decoded]:
    """Greedy-decode every batch of ``loader`` (model put in eval mode, restored afterwards)."""
    was_training = model.training
    model.eval()
    results: list[Decoded] = []
    use_amp = amp and device.type == "cuda"
    for batch in track(loader, desc, total=len(loader), unit="batch", leave=False):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch.model_input(device))
        results.extend(codec.decode(logits.float().softmax(-1).cpu().numpy()))
    model.train(was_training)
    return results


def summarize_crops(
    crops: Sequence[LineCrop], decoded: Sequence[Decoded]
) -> tuple[TextMetrics, list[CropPrediction]]:
    """Metrics over crops (lines grouped per image) and per-crop predictions."""
    if len(crops) != len(decoded):
        raise ValueError(f"{len(crops)} crops vs {len(decoded)} predictions")
    preds = [
        CropPrediction(c.crop_id, c.image_id, c.line_index, c.text, d.text, d.confidence)
        for c, d in zip(crops, decoded, strict=True)
    ]
    groups: dict[str, list[CropPrediction]] = {}
    for p in preds:
        groups.setdefault(p.image_id, []).append(p)
    ordered = [sorted(g, key=lambda p: p.line_index) for g in groups.values()]
    metrics = summarize(
        [[p.prediction for p in g] for g in ordered], [[p.text for p in g] for g in ordered]
    )
    return metrics, preds


def evaluate_crops(
    model: torch.nn.Module,
    dataset: CropDataset,
    device: torch.device,
    codec: CtcCodec,
    batch_size: int = 64,
    num_workers: int = 2,
    amp: bool = True,
    desc: str = "eval",
) -> tuple[TextMetrics, list[CropPrediction]]:
    """Run ``model`` over an (unaugmented) crop dataset and summarize."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=Collate(codec),
        worker_init_fn=worker_init,
        pin_memory=device.type == "cuda",
    )
    decoded = predict(model, loader, device, codec, amp, desc)
    return summarize_crops(dataset.crops, decoded)


def write_predictions(predictions: Sequence[CropPrediction], path: Path) -> None:
    """Per-crop predictions as JSON Lines (public data only: contains MRZ text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in predictions:
            fh.write(json.dumps(asdict(p)) + "\n")


def evaluate_checkpoint(
    checkpoint: Path,
    datasets: Sequence[str],
    crops_root: Path,
    out_dir: Path,
    window: WindowConfig | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
) -> dict[str, TextMetrics]:
    """Evaluate a training checkpoint on the (non-cut-off) crops of each test dataset.

    Writes ``<out_dir>/test_<dataset>.json`` (metrics) and ``test_<dataset>_predictions.jsonl``.
    """
    from mrz.ocr.model import OcrModelConfig, build_model
    from mrz.ocr.preprocess import OcrInputSpec
    from mrz.utils.checkpoint import load_checkpoint
    from mrz.utils.device import get_device

    state = load_checkpoint(checkpoint)
    config = state["config"]
    device = get_device()
    codec = CtcCodec()
    model = build_model(OcrModelConfig.model_validate(config["model"]), codec)
    model.load_state_dict(state["model"])
    model.to(device)
    spec = OcrInputSpec(config["input_height"], config["input_width"])
    window = window or WindowConfig.model_validate(config["data"]["eval_window"])

    results: dict[str, TextMetrics] = {}
    for name in datasets:
        cache_dir = crops_root / name
        crops = select_crops(read_index(cache_dir))
        dataset = CropDataset(crops, {name: cache_dir}, None, window, spec)
        metrics, preds = evaluate_crops(
            model, dataset, device, codec, batch_size, num_workers, desc=f"test {name}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"test_{name}.json").write_text(
            json.dumps({"checkpoint": str(checkpoint), **asdict(metrics)}, indent=2), "utf-8"
        )
        write_predictions(preds, out_dir / f"test_{name}_predictions.jsonl")
        logger.info(
            "%s: line acc %.4f, CER %.4f, full MRZ %.4f (%d lines)",
            name,
            metrics.line_accuracy,
            metrics.cer,
            metrics.full_mrz_accuracy,
            metrics.n_lines,
        )
        results[name] = metrics
    return results
