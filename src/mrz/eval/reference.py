"""The paper's reference numbers we compare against (docs/PAPER_REFERENCE.md, Sec. 6).

All values are percentages. OCR rows are on ground-truth line crops. For MIDV-LAIT the paper only
reports the MIDV-500-fine-tuned recognizer (Exp 1); it is the closest available target for our
MIDV-2020-fine-tuned model.

Detection rows are Exp 2 (train MIDV-2020). The paper has no MobileNetV3 U-Net; its closest
reference is the U-Net with a ResNet-50 encoder (``unet_r50``).
"""

from typing import Final

# OCR on ground-truth crops: {test set: {stage: {metric: value}}}
OCR: Final[dict[str, dict[str, dict[str, float]]]] = {
    "midv500": {
        "synth": {"full_mrz_accuracy": 53.64, "line_accuracy": 65.84, "cer": 4.93, "pcr": 95.07},
        "finetuned": {
            "full_mrz_accuracy": 66.06,
            "line_accuracy": 76.81,
            "cer": 1.57,
            "pcr": 98.43,
        },
    },
    "midvlait": {
        "synth": {"full_mrz_accuracy": 52.70, "line_accuracy": 65.23, "cer": 5.11, "pcr": 94.89},
        "finetuned": {
            "full_mrz_accuracy": 66.03,
            "line_accuracy": 76.13,
            "cer": 1.52,
            "pcr": 98.48,
        },
    },
}


def compare_ocr(
    dataset: str, stage: str, ours: dict[str, float]
) -> list[dict[str, float | str | None]]:
    """Rows ``{metric, ours, paper, gap}`` (in %) for a notebook table.

    Args:
        dataset: Test set name (``midv500`` or ``midvlait``).
        stage: ``synth`` or ``finetuned``.
        ours: Our metrics as fractions (``TextMetrics`` fields).
    """
    paper = OCR.get(dataset, {}).get(stage, {})
    rows: list[dict[str, float | str | None]] = []
    for metric in ("full_mrz_accuracy", "line_accuracy", "cer", "pcr"):
        value = 100 * ours[metric]
        target = paper.get(metric)
        rows.append(
            {
                "dataset": dataset,
                "metric": metric,
                "ours": round(value, 2),
                "paper": target,
                "gap": None if target is None else round(value - target, 2),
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
