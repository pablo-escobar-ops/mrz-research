"""The paper's reference numbers we compare against (docs/PAPER_REFERENCE.md, Sec. 6).

All values are percentages. OCR rows are on ground-truth line crops (Table III), except
``midv500_full_page``: PCR on MIDV-500 images whose four document corners are in frame
(Table VI, 5,142 lines).

Not every paper row matches our protocol (``same_protocol``). For MIDV-LAIT the paper reports
only the **MIDV-500**-fine-tuned recognizer (Exp 1), so our MIDV-2020-fine-tuned model has no
like-for-like target there; the row is kept as the closest available number.

Detection rows are Exp 2 (train MIDV-2020). The paper has no MobileNetV3 U-Net; its closest
reference is the U-Net with a ResNet-50 encoder (``unet_r50``).
"""

from dataclasses import dataclass, field
from typing import Final


@dataclass(frozen=True, slots=True)
class PaperOcrRow:
    """One recognizer row of the paper."""

    model: str  # as named in the paper
    same_protocol: bool  # trained like our stage of the same name
    metrics: dict[str, float] = field(default_factory=dict)


OCR_METRICS: Final = ("full_mrz_accuracy", "line_accuracy", "cer", "pcr")

# OCR on ground-truth crops: {test set: {stage: row}}. No paper row for ``zero_shot``.
OCR: Final[dict[str, dict[str, PaperOcrRow]]] = {
    "midv500": {
        "synth": PaperOcrRow(
            "SVTRv2 (Syn-MRZ)",
            True,
            {"full_mrz_accuracy": 53.64, "line_accuracy": 65.84, "cer": 4.93, "pcr": 95.07},
        ),
        "finetuned": PaperOcrRow(
            "SVTRv2 (MIDV-2020 ft, Exp 2)",
            True,
            {"full_mrz_accuracy": 66.06, "line_accuracy": 76.81, "cer": 1.57, "pcr": 98.43},
        ),
    },
    "midv500_full_page": {
        "synth": PaperOcrRow("SVTRv2 (Syn-MRZ), Table VI", True, {"pcr": 95.66}),
        "finetuned": PaperOcrRow("SVTRv2 (MIDV-2020 ft), Table VI", True, {"pcr": 98.62}),
    },
    "midvlait": {
        "synth": PaperOcrRow(
            "SVTRv2 (Syn-MRZ)",
            True,
            {"full_mrz_accuracy": 52.70, "line_accuracy": 65.23, "cer": 5.11, "pcr": 94.89},
        ),
        "finetuned": PaperOcrRow(
            "SVTRv2 (MIDV-500 ft, Exp 1)",
            False,
            {"full_mrz_accuracy": 66.03, "line_accuracy": 76.13, "cer": 1.52, "pcr": 98.48},
        ),
    },
}


def compare_ocr(
    dataset: str,
    stage: str,
    ours: dict[str, float],
    intervals: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, float | str | bool | None]]:
    """Rows ``{metric, ours, ours_low, ours_high, paper, gap, paper_model, same_protocol}``.

    Values are in %. ``ours_low``/``ours_high`` is our 95% document-bootstrap interval; a gap
    whose interval contains the paper value is not a clear difference.

    Args:
        dataset: Test set name (``midv500``, ``midv500_full_page``, ``midvlait``, ...).
        stage: ``zero_shot``, ``synth`` or ``finetuned``.
        ours: Our metrics as fractions (``TextMetrics`` fields).
        intervals: Our bootstrap intervals as fractions, by metric.
    """
    row = OCR.get(dataset, {}).get(stage)
    rows: list[dict[str, float | str | bool | None]] = []
    for metric in OCR_METRICS:
        value = 100 * ours[metric]
        target = row.metrics.get(metric) if row else None
        low, high = (intervals or {}).get(metric, (float("nan"), float("nan")))
        rows.append(
            {
                "dataset": dataset,
                "metric": metric,
                "ours": round(value, 2),
                "ours_low": round(100 * low, 2),
                "ours_high": round(100 * high, 2),
                "paper": target,
                "gap": None if target is None else round(value - target, 2),
                "paper_model": row.model if row else None,
                "same_protocol": row.same_protocol if row else None,
            }
        )
    return rows


# Detection, Exp 2 (train MIDV-2020): {test set: {model: {metric: value}}}
DETECTION: Final[dict[str, dict[str, dict[str, float]]]] = {
    "midv500": {
        "dinov2_s": {"miou": 86.94, "f1": 97.90},
        "unet_r50": {"miou": 87.08, "f1": 98.23},
    },
    "midvlait": {
        "dinov2_s": {"miou": 83.26, "f1": 95.01},
        "unet_r50": {"miou": 83.07, "f1": 93.66},
    },
}

# Our detector candidate -> the paper row it is compared with.
DETECTION_COUNTERPART: Final[dict[str, str]] = {"dinov2_s": "dinov2_s", "mnv3_unet": "unet_r50"}


def compare_detection(
    dataset: str, arch: str, ours: dict[str, float]
) -> list[dict[str, float | str | None]]:
    """Rows ``{metric, ours, paper, gap}`` (in %) for a notebook table.

    Args:
        dataset: Test set name (``midv500`` or ``midvlait``).
        arch: Our candidate (``dinov2_s`` or ``mnv3_unet``).
        ours: Our metrics as fractions (``DetectionMetrics`` fields).
    """
    reference = DETECTION_COUNTERPART.get(arch, arch)
    paper = DETECTION.get(dataset, {}).get(reference, {})
    rows: list[dict[str, float | str | None]] = []
    for metric in ("miou", "f1"):
        value = 100 * ours[metric]
        target = paper.get(metric)
        rows.append(
            {
                "dataset": dataset,
                "model": arch,
                "paper_model": reference,
                "metric": metric,
                "ours": round(value, 2),
                "paper": target,
                "gap": None if target is None else round(value - target, 2),
            }
        )
    return rows


# End-to-end, Exp 2 (train MIDV-2020), Table IV: per-document means of full-MRZ accuracy, line
# accuracy and CER, in %. {test set: {detector: {metric: value}}}
E2E: Final[dict[str, dict[str, dict[str, float]]]] = {
    "midv500": {
        "dinov2_s": {"full_mrz_accuracy": 67.60, "line_accuracy": 78.72, "cer": 1.75},
        "unet_r50": {"full_mrz_accuracy": 71.14, "line_accuracy": 79.50, "cer": 2.60},
    },
    "midvlait": {
        "dinov2_s": {"full_mrz_accuracy": 82.62, "line_accuracy": 90.38, "cer": 0.33},
        "unet_r50": {"full_mrz_accuracy": 86.77, "line_accuracy": 92.54, "cer": 0.27},
    },
}

# Prior-work comparison on MIDV-500 (Sec. III): share of images with CER < 50%, in %.
DETECTION_QUALITY: Final[dict[str, float]] = {"dinov2_s": 99.45, "unet_r50": 98.95}


def compare_e2e(
    dataset: str,
    arch: str,
    ours: dict[str, float],
    intervals: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, float | str | None]]:
    """Rows ``{metric, ours, ours_low, ours_high, paper, gap}`` (in %) for a notebook table.

    Args:
        dataset: Test set name (``midv500`` or ``midvlait``).
        arch: Our detector (``dinov2_s`` or ``mnv3_unet``).
        ours: Per-document means as fractions (``E2EResult.headline()``).
        intervals: Our bootstrap intervals as fractions, by metric.
    """
    reference = DETECTION_COUNTERPART.get(arch, arch)
    paper = E2E.get(dataset, {}).get(reference, {})
    rows: list[dict[str, float | str | None]] = []
    for metric in ("full_mrz_accuracy", "line_accuracy", "cer"):
        value = 100 * ours[metric]
        target = paper.get(metric)
        low, high = (intervals or {}).get(metric, (float("nan"), float("nan")))
        rows.append(
            {
                "dataset": dataset,
                "model": arch,
                "paper_model": reference,
                "metric": metric,
                "ours": round(value, 2),
                "ours_low": round(100 * low, 2),
                "ours_high": round(100 * high, 2),
                "paper": target,
                "gap": None if target is None else round(value - target, 2),
            }
        )
    return rows
