"""End-to-end evaluation on full images (paper, Sec. II-F and Table IV).

Images are the manifest's ``e2e_usable`` view: a well-formed MRZ with no line cut off by the
frame (paper, Sec. II-E). Every image is one "document" in the paper's sense, so the headline
numbers are per-document means: full-MRZ accuracy (exact match of all lines), mean line
accuracy and mean CER. Corpus-level line accuracy, CER and PCR are reported too, plus the
"detection quality" of Gayer et al. (share of images with CER < 50%).

Intervals are 95% bootstraps over physical documents (``doc_id``), as for the OCR evaluation
(DEVIATIONS #23). Images are decoded on a thread pool one batch ahead of the pipeline, and the
time the pipeline waits for them is reported as ``load_wait``.
"""

import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from mrz.data.imageio import read_bgr
from mrz.data.schema import ManifestRecord
from mrz.eval.stats import benjamini_hochberg, cluster_bootstrap_ci, paired_wilcoxon
from mrz.eval.text_metrics import (
    LineCounts,
    TextMetrics,
    document_counts,
    is_exact_document,
    summarize,
)
from mrz.pipeline.pipeline import MrzPipeline, MrzReading, StageTimes
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

DETECTION_QUALITY_CER = 0.5  # Gayer et al.: an MRZ counts as detected if its CER < 50%


@dataclass(frozen=True, slots=True)
class E2EPrediction:
    """Pipeline output for one test image (public data only: contains MRZ text)."""

    image_id: str
    doc_id: str
    capture: str
    doc_fully_visible: bool
    gt: list[str]
    pred: list[str]
    candidate: str | None
    valid: bool
    failure: str | None
    cer: float
    line_accuracy: float
    exact: bool
    line_count_retry: bool = False  # the kept reading came from the line-count retry


@dataclass(frozen=True, slots=True)
class E2EResult:
    """Metrics of one test set.

    Attributes:
        metrics: Corpus metrics and per-document means (``TextMetrics``).
        detection_quality: Share of images read with CER < 50%.
        intervals: Metric -> 95% document-bootstrap interval (fractions).
        outcomes: Rates of valid check digits, fallback use and failure reasons.
        timing: Per-image milliseconds per stage, ``total`` and ``wall``, plus ``images_per_s``.
    """

    metrics: TextMetrics
    detection_quality: float
    intervals: dict[str, tuple[float, float]]
    outcomes: dict[str, float]
    timing: dict[str, float] = field(default_factory=dict)

    def headline(self) -> dict[str, float]:
        """The paper's Table IV metrics (per-document means) as fractions."""
        return {
            "full_mrz_accuracy": self.metrics.full_mrz_accuracy,
            "line_accuracy": self.metrics.mean_document_line_accuracy,
            "cer": self.metrics.mean_document_cer,
        }


def _read_rgb(path: Path) -> npt.NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2RGB), dtype=np.uint8)


def predict_records(
    pipeline: MrzPipeline,
    records: Sequence[ManifestRecord],
    raw_root: Path,
    batch_size: int = 8,
    io_workers: int = 2,
    times: StageTimes | None = None,
    desc: str = "e2e",
) -> tuple[list[E2EPrediction], StageTimes, float]:
    """Run the pipeline over records; returns predictions, stage times and wall seconds."""
    times = times if times is not None else StageTimes()
    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
    preds: list[E2EPrediction] = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, io_workers)) as io:

        def submit(batch: Sequence[ManifestRecord]) -> list[Future[npt.NDArray[np.uint8]]]:
            return [io.submit(_read_rgb, raw_root / r.image_path) for r in batch]

        pending = submit(batches[0]) if batches else []
        for k, batch in enumerate(track(batches, desc, total=len(batches), unit="batch")):
            with times.stage("load_wait"):
                images = [f.result() for f in pending]
            if k + 1 < len(batches):
                pending = submit(batches[k + 1])
            readings = pipeline.read_many(images, times)
            preds.extend(_prediction(r, p) for r, p in zip(batch, readings, strict=True))
    return preds, times, time.perf_counter() - start


def _prediction(record: ManifestRecord, reading: MrzReading) -> E2EPrediction:
    gt, pred = record.texts, list(reading.lines)
    counts = document_counts(pred, gt)
    return E2EPrediction(
        image_id=record.image_id,
        doc_id=record.doc_id,
        capture=record.capture,
        doc_fully_visible=record.flags.doc_fully_visible,
        gt=gt,
        pred=pred,
        candidate=reading.candidate,
        valid=reading.valid,
        failure=reading.failure,
        cer=counts.cer,
        line_accuracy=counts.line_accuracy,
        exact=is_exact_document(pred, gt),
        line_count_retry=reading.line_count_retry,
    )


# metric -> per-image (numerator, denominator) contribution, for the document bootstrap.
_CLUSTER_RATIOS: dict[str, Callable[[E2EPrediction, LineCounts], tuple[float, float]]] = {
    "full_mrz_accuracy": lambda p, _c: (float(p.exact), 1.0),
    "line_accuracy": lambda p, _c: (p.line_accuracy, 1.0),  # per-document mean
    "cer": lambda p, _c: (p.cer, 1.0),  # per-document mean
    "corpus_line_accuracy": lambda _p, c: (c.correct_lines, c.gt_lines),
    "corpus_cer": lambda _p, c: (c.edits, c.gt_chars),
    "detection_quality": lambda p, _c: (float(p.cer < DETECTION_QUALITY_CER), 1.0),
}


def score(
    preds: Sequence[E2EPrediction], times: StageTimes | None = None, wall_seconds: float = 0.0
) -> E2EResult:
    """Metrics, document-bootstrap intervals, outcome rates and timing of a prediction set.

    Raises:
        ValueError: if ``preds`` is empty.
    """
    if not preds:
        raise ValueError("cannot score an empty prediction set")
    metrics = summarize([p.pred for p in preds], [p.gt for p in preds])
    by_doc: dict[str, list[tuple[E2EPrediction, LineCounts]]] = {}
    for p in preds:
        by_doc.setdefault(p.doc_id, []).append((p, document_counts(p.pred, p.gt)))
    intervals = {}
    for metric, ratio in _CLUSTER_RATIOS.items():
        pairs = [[ratio(p, c) for p, c in items] for items in by_doc.values()]
        intervals[metric] = cluster_bootstrap_ci(
            [sum(n for n, _ in doc) for doc in pairs], [sum(d for _, d in doc) for doc in pairs]
        )
    n = len(preds)
    outcomes: dict[str, float] = {
        "valid_rate": sum(p.valid for p in preds) / n,
        "used_line_count_retry": sum(p.line_count_retry for p in preds) / n,
        "no_reading_rate": sum(not p.pred for p in preds) / n,
    }
    for candidate in ("quad", "rotated", "quad_180", "rotated_180"):
        outcomes[f"used_{candidate}"] = sum(p.candidate == candidate for p in preds) / n
    for reason in sorted({p.failure for p in preds if p.failure}):
        outcomes[f"failure_{reason}"] = sum(p.failure == reason for p in preds) / n
    timing: dict[str, float] = {}
    if times is not None and times.images:
        timing = times.per_image_ms()
        outcomes["fallback_rate"] = times.fallbacks / times.images
        outcomes["line_retry_rate"] = times.line_retries / times.images
        outcomes["ocr_lines_per_image"] = times.ocr_lines / times.images
        if wall_seconds > 0:
            timing["wall"] = 1000 * wall_seconds / times.images
            timing["images_per_s"] = times.images / wall_seconds
    return E2EResult(
        metrics=metrics,
        detection_quality=sum(p.cer < DETECTION_QUALITY_CER for p in preds) / n,
        intervals=intervals,
        outcomes=outcomes,
        timing=timing,
    )


def write_predictions(preds: Sequence[E2EPrediction], path: Path) -> None:
    """Per-image predictions as JSON Lines (public data only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(asdict(p)) + "\n")


def read_predictions(path: Path) -> list[E2EPrediction]:
    """Read a ``write_predictions`` file."""
    with path.open(encoding="utf-8") as fh:
        return [E2EPrediction(**json.loads(line)) for line in fh if line.strip()]


def write_result(result: E2EResult, path: Path, source: str = "") -> None:
    """Metrics, intervals, outcomes and timing as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"source": source, **asdict(result)}
    path.write_text(json.dumps(payload, indent=2), "utf-8")


def evaluate(
    pipeline: MrzPipeline,
    records: Sequence[ManifestRecord],
    raw_root: Path,
    out_dir: Path | None = None,
    name: str = "e2e",
    batch_size: int = 8,
    io_workers: int = 2,
) -> tuple[E2EResult, list[E2EPrediction]]:
    """Predict and score; optionally write ``<out_dir>/<name>.json`` and the predictions."""
    preds, times, wall = predict_records(
        pipeline, records, raw_root, batch_size, io_workers, desc=name
    )
    result = score(preds, times, wall)
    m = result.metrics
    logger.info(
        "%s: full MRZ %.4f, line acc %.4f, CER %.4f (per-image means) on %d images, "
        "%.1f images/s, valid checks %.3f, fallback %.3f",
        name,
        m.full_mrz_accuracy,
        m.mean_document_line_accuracy,
        m.mean_document_cer,
        m.n_documents,
        result.timing.get("images_per_s", 0.0),
        result.outcomes["valid_rate"],
        result.outcomes.get("fallback_rate", 0.0),
    )
    if out_dir is not None:
        write_result(result, out_dir / f"{name}.json")
        write_predictions(preds, out_dir / f"{name}_predictions.jsonl")
    return result, preds


PAIRED_METRICS: dict[str, Callable[[E2EPrediction], float]] = {
    "cer": lambda p: p.cer,
    "line_accuracy": lambda p: p.line_accuracy,
    "full_mrz_accuracy": lambda p: float(p.exact),
}


def paired_comparison(
    a: dict[str, Sequence[E2EPrediction]], b: dict[str, Sequence[E2EPrediction]]
) -> list[dict[str, float | str | int]]:
    """Paired Wilcoxon tests of two systems on the same images, BH-corrected over the family.

    Args:
        a: Test set name -> predictions of system A.
        b: Test set name -> predictions of system B (same images, any order).

    Returns:
        One row per (test set, metric) with ``mean_a``, ``mean_b``, ``p_value`` and ``p_adjusted``.

    Raises:
        ValueError: if a test set's image ids differ between the systems.
    """
    rows: list[dict[str, float | str | int]] = []
    for name in sorted(set(a) & set(b)):
        pa = {p.image_id: p for p in a[name]}
        pb = {p.image_id: p for p in b[name]}
        if pa.keys() != pb.keys():
            raise ValueError(f"{name}: the two systems were evaluated on different images")
        ids = sorted(pa)
        for metric, value in PAIRED_METRICS.items():
            xa = [value(pa[i]) for i in ids]
            xb = [value(pb[i]) for i in ids]
            test = paired_wilcoxon(xa, xb)
            rows.append(
                {
                    "dataset": name,
                    "metric": metric,
                    "n": test.n_pairs,
                    "mean_a": float(np.mean(xa)),
                    "mean_b": float(np.mean(xb)),
                    "p_value": test.p_value,
                }
            )
    for row, adjusted in zip(
        rows, benjamini_hochberg([float(r["p_value"]) for r in rows]), strict=True
    ):
        row["p_adjusted"] = adjusted
    return rows
