"""OCR evaluation on ground-truth line crops (paper, Sec. II-F: CER, PCR, line accuracy).

Lines are grouped back into their image (ordered by line index). Corpus-level CER, PCR and line
accuracy use every evaluated line. Document-level metrics (``full_mrz_accuracy``,
``n_documents`` and the per-document means) use only **complete** images, i.e. images whose
evaluated lines are the full MRZ (2 lines for TD2/TD3, 3 for TD1). An image with a cut-off line
keeps its other line for the line metrics but is not a "document whose complete MRZ is
recognized" (paper, Sec. II-F), so it would otherwise be an easier one-line document.

Test results also carry 95% intervals from a bootstrap over physical documents (``doc_id``) and
a per-document breakdown: MIDV-500 has 15 documents and MIDV-LAIT 34, and the frames of one
document are strongly correlated (NOT IN PAPER).
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mrz.core.formats import MrzFormat
from mrz.eval.stats import cluster_bootstrap_ci
from mrz.eval.text_metrics import LineCounts, TextMetrics, document_counts, summarize
from mrz.ocr.augment import WindowConfig
from mrz.ocr.codec import CtcCodec, Decoded
from mrz.ocr.crops import LineCrop, read_index, select_crops
from mrz.ocr.data import Collate, CropDataset, worker_init
from mrz.ocr.preprocess import OcrInputSpec
from mrz.utils.logging import get_logger
from mrz.utils.progress import track
from mrz.utils.provenance import fingerprint, git_info

logger = get_logger(__name__)

# Line length -> number of MRZ lines (30: TD1; 36: TD2/MRV-B; 44: TD3/MRV-A).
_LINES_PER_LENGTH = {f.line_length: f.n_lines for f in MrzFormat}

# Metric -> (numerator, denominator) of its ratio over a set of lines, for bootstrapping.
_RATIOS: dict[str, Callable[[LineCounts, int, int], tuple[float, float]]] = {
    "line_accuracy": lambda c, _e, _n: (c.correct_lines, c.gt_lines),
    "cer": lambda c, _e, _n: (c.edits, c.gt_chars),
    "pcr": lambda c, _e, _n: (c.gt_chars - c.capped_edits, c.gt_chars),
    "full_mrz_accuracy": lambda _c, exact, n_docs: (exact, n_docs),
}


@dataclass(frozen=True, slots=True)
class CropPrediction:
    """Prediction for one cached line crop."""

    crop_id: str
    image_id: str
    doc_id: str
    line_index: int
    text: str
    prediction: str
    confidence: float


@dataclass(frozen=True, slots=True)
class DocumentScore:
    """Metrics of one physical document (all its evaluated frames)."""

    doc_id: str
    n_images: int
    n_complete_images: int
    n_lines: int
    line_accuracy: float
    cer: float
    full_mrz_accuracy: float | None  # None: no complete image


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Metrics of one test set, with document-level uncertainty."""

    metrics: TextMetrics
    intervals: dict[str, tuple[float, float]]  # metric -> 95% bootstrap interval (fractions)
    per_document: list[DocumentScore]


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


def _by_image(preds: Sequence[CropPrediction]) -> list[list[CropPrediction]]:
    groups: dict[str, list[CropPrediction]] = {}
    for p in preds:
        groups.setdefault(p.image_id, []).append(p)
    return [sorted(g, key=lambda p: p.line_index) for g in groups.values()]


def is_complete(image: Sequence[CropPrediction]) -> bool:
    """True if an image's evaluated lines are its whole MRZ (no line cut off or skipped)."""
    expected = _LINES_PER_LENGTH.get(len(image[0].text))
    return expected == len(image) and [p.line_index for p in image] == list(range(expected))


def summarize_predictions(preds: Sequence[CropPrediction]) -> TextMetrics:
    """Line metrics over all predictions, document metrics over complete images only.

    Raises:
        ValueError: if ``preds`` is empty.
    """
    images = _by_image(preds)
    if not images:
        raise ValueError("cannot summarize an empty evaluation set")
    lines = summarize(
        [[p.prediction for p in g] for g in images], [[p.text for p in g] for g in images]
    )
    complete = [g for g in images if is_complete(g)]
    if not complete:
        return replace(lines, n_documents=0, full_mrz_accuracy=0.0)
    docs = summarize(
        [[p.prediction for p in g] for g in complete], [[p.text for p in g] for g in complete]
    )
    return replace(
        lines,
        n_documents=docs.n_documents,
        full_mrz_accuracy=docs.full_mrz_accuracy,
        mean_document_line_accuracy=docs.mean_document_line_accuracy,
        mean_document_cer=docs.mean_document_cer,
    )


def _image_stats(image: Sequence[CropPrediction]) -> tuple[LineCounts, int, int]:
    """Line counts of one image, whether it is exactly read, and whether it is complete."""
    complete = is_complete(image)
    counts = document_counts([p.prediction for p in image], [p.text for p in image])
    exact = complete and all(p.prediction == p.text for p in image)
    return counts, int(exact), int(complete)


def _by_document(preds: Sequence[CropPrediction]) -> dict[str, list[tuple[LineCounts, int, int]]]:
    """``_image_stats`` of every image, grouped by physical document."""
    by_doc: dict[str, list[tuple[LineCounts, int, int]]] = {}
    for image in _by_image(preds):
        by_doc.setdefault(image[0].doc_id, []).append(_image_stats(image))
    return by_doc


def per_document(preds: Sequence[CropPrediction]) -> list[DocumentScore]:
    """Metrics per physical document, sorted by line accuracy (worst first)."""
    scores = []
    for doc_id, stats in _by_document(preds).items():
        counts = sum((s[0] for s in stats), LineCounts())
        n_complete = sum(s[2] for s in stats)
        scores.append(
            DocumentScore(
                doc_id=doc_id,
                n_images=len(stats),
                n_complete_images=n_complete,
                n_lines=counts.gt_lines,
                line_accuracy=counts.line_accuracy,
                cer=counts.cer,
                full_mrz_accuracy=sum(s[1] for s in stats) / n_complete if n_complete else None,
            )
        )
    return sorted(scores, key=lambda s: s.line_accuracy)


def bootstrap_intervals(
    preds: Sequence[CropPrediction],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Bootstrap intervals of the corpus metrics, resampling physical documents."""
    clusters = [
        (
            sum((s[0] for s in stats), LineCounts()),
            sum(s[1] for s in stats),
            sum(s[2] for s in stats),
        )
        for stats in _by_document(preds).values()
    ]
    intervals = {}
    for metric, ratio in _RATIOS.items():
        pairs = [ratio(*cluster) for cluster in clusters]
        intervals[metric] = cluster_bootstrap_ci(
            [p[0] for p in pairs], [p[1] for p in pairs], n_resamples, confidence, seed
        )
    return intervals


def score_predictions(preds: Sequence[CropPrediction]) -> EvalResult:
    """Metrics, bootstrap intervals and per-document breakdown of a set of predictions."""
    return EvalResult(summarize_predictions(preds), bootstrap_intervals(preds), per_document(preds))


def summarize_crops(
    crops: Sequence[LineCrop], decoded: Sequence[Decoded]
) -> tuple[TextMetrics, list[CropPrediction]]:
    """Metrics over crops (see module docstring) and per-crop predictions."""
    if len(crops) != len(decoded):
        raise ValueError(f"{len(crops)} crops vs {len(decoded)} predictions")
    preds = [
        CropPrediction(c.crop_id, c.image_id, c.doc_id, c.line_index, c.text, d.text, d.confidence)
        for c, d in zip(crops, decoded, strict=True)
    ]
    return summarize_predictions(preds), preds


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


def full_page_images(manifest: Path) -> set[str]:
    """Image ids whose four document corners lie inside the frame (``doc_fully_visible``).

    This is the paper's filter for its MIDV-500 comparison with prior work (Table VI, 5,142
    lines, after Chernyshova et al.).
    """
    from mrz.data.manifest import read_manifest

    return {r.image_id for r in read_manifest(manifest) if r.flags.doc_fully_visible}


def _write_result(
    result: EvalResult, key: str, out_dir: Path, source: str, inputs: dict[str, Any]
) -> None:
    payload = {
        "source": source,
        "inputs": inputs,  # fingerprints of the test data and code (docs/REPRODUCIBILITY.md)
        **asdict(result.metrics),
        "intervals": result.intervals,
        "per_document": [asdict(d) for d in result.per_document],
    }
    (out_dir / f"test_{key}.json").write_text(json.dumps(payload, indent=2), "utf-8")
    m = result.metrics
    logger.info(
        "%s: line acc %.4f, CER %.4f, full MRZ %.4f (%d lines, %d complete images)",
        key,
        m.line_accuracy,
        m.cer,
        m.full_mrz_accuracy,
        m.n_lines,
        m.n_documents,
    )


def evaluate_model(
    model: torch.nn.Module,
    spec: OcrInputSpec,
    window: WindowConfig,
    datasets: Sequence[str],
    crops_root: Path,
    out_dir: Path,
    manifests_dir: Path | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
    source: str = "",
) -> dict[str, EvalResult]:
    """Evaluate ``model`` on the (non-cut-off) crops of each test dataset.

    For every dataset ``name`` this writes ``<out_dir>/test_<name>.json`` (metrics, intervals,
    per-document breakdown) and ``test_<name>_predictions.jsonl``. If ``manifests_dir`` holds
    ``<name>.jsonl``, the full-page subset (``full_page_images``) is reported as well, under
    ``<name>_full_page``.
    """
    from mrz.utils.device import get_device

    device = get_device()
    model.to(device)
    codec = CtcCodec()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, EvalResult] = {}
    for name in datasets:
        cache_dir = crops_root / name
        crops = select_crops(read_index(cache_dir))
        dataset = CropDataset(crops, {name: cache_dir}, None, window, spec)
        _, preds = evaluate_crops(
            model, dataset, device, codec, batch_size, num_workers, desc=f"test {name}"
        )
        write_predictions(preds, out_dir / f"test_{name}_predictions.jsonl")
        results[name] = score_predictions(preds)
        manifest = manifests_dir / f"{name}.jsonl" if manifests_dir else None
        inputs = {
            "crop_index": fingerprint(cache_dir / "index.jsonl"),
            "manifest": None if manifest is None else fingerprint(manifest),
            "git": git_info(),
        }
        _write_result(results[name], name, out_dir, source, inputs)
        if manifest is not None and manifest.is_file():
            keep = full_page_images(manifest)
            subset = [p for p in preds if p.image_id in keep]
            if subset:
                key = f"{name}_full_page"
                results[key] = score_predictions(subset)
                _write_result(results[key], key, out_dir, source, inputs)
    return results


def evaluate_checkpoint(
    checkpoint: Path,
    datasets: Sequence[str],
    crops_root: Path,
    out_dir: Path,
    manifests_dir: Path | None = None,
    window: WindowConfig | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
) -> dict[str, EvalResult]:
    """Load a training checkpoint and run ``evaluate_model`` with its input spec and window."""
    from mrz.ocr.model import OcrModelConfig, build_model
    from mrz.utils.checkpoint import load_checkpoint

    state = load_checkpoint(checkpoint)
    config = state["config"]
    model = build_model(OcrModelConfig.model_validate(config["model"]), CtcCodec())
    model.load_state_dict(state["model"])
    spec = OcrInputSpec(config["input_height"], config["input_width"])
    window = window or WindowConfig.model_validate(config["data"]["eval_window"])
    return evaluate_model(
        model,
        spec,
        window,
        datasets,
        crops_root,
        out_dir,
        manifests_dir,
        batch_size,
        num_workers,
        source=str(checkpoint),
    )
