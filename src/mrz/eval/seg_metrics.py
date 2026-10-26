"""Detection metrics: pixel IoU / mIoU and oriented-box object P/R/F1 (paper, Sec. II-F).

Each image contains at most one MRZ, so object matching is one-to-one per image: the predicted
oriented box (from the largest connected component of the predicted mask) is a true positive at
threshold ``t`` if its IoU with the ground-truth box is ``>= t``.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

BoolMask = npt.NDArray[np.bool_]
Quad = npt.NDArray[np.float32]  # (4, 2) corner points, image coordinates

# Paper: "oriented-box IoU averaged over thresholds 0.50-0.80". Step 0.05: NOT IN PAPER.
DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def mask_iou(pred: BoolMask, gt: BoolMask) -> float:
    """Pixel IoU of two boolean masks. Two empty masks have IoU 1.0.

    Raises:
        ValueError: if the shapes differ.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum()) / float(union)


def binarize(prob: npt.NDArray[np.floating], threshold: float = 0.5) -> BoolMask:
    """Threshold a probability map into a boolean mask."""
    return np.asarray(prob >= threshold, dtype=np.bool_)


def largest_component(mask: BoolMask) -> BoolMask:
    """Keep only the largest 8-connected foreground component (empty input -> empty output)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.bool_)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.asarray(labels == largest, dtype=np.bool_)


def oriented_box_from_mask(mask: BoolMask) -> Quad | None:
    """Minimum-area rotated rectangle around the largest component, or None if empty."""
    component = largest_component(mask)
    points = cv2.findNonZero(component.astype(np.uint8))
    if points is None:
        return None
    return np.asarray(cv2.boxPoints(cv2.minAreaRect(points)), dtype=np.float32)


def polygon_iou(a: Quad, b: Quad) -> float:
    """IoU of two convex polygons given as (N, 2) point arrays."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    area_a = abs(float(cv2.contourArea(a32)))
    area_b = abs(float(cv2.contourArea(b32)))
    inter, _ = cv2.intersectConvexConvex(a32, b32)
    union = area_a + area_b - float(inter)
    return float(inter) / union if union > 0 else 0.0


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    """Aggregate detection metrics. Rates are fractions in [0, 1]."""

    n_images: int
    miou: float
    miou_std: float
    precision: float
    recall: float
    f1: float


def object_prf(
    pred_boxes: Sequence[Quad | None],
    gt_boxes: Sequence[Quad | None],
    thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> tuple[float, float, float]:
    """Precision, recall and F1 averaged over IoU thresholds (one object per image max)."""
    ious = [
        polygon_iou(p, g) if p is not None and g is not None else 0.0
        for p, g in zip(pred_boxes, gt_boxes, strict=True)
    ]
    n_pred = sum(p is not None for p in pred_boxes)
    n_gt = sum(g is not None for g in gt_boxes)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        tp = sum(iou >= t for iou in ious)
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_gt if n_gt else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    k = len(thresholds)
    return sum(precisions) / k, sum(recalls) / k, sum(f1s) / k


def summarize_detection(
    pred_masks: Sequence[BoolMask],
    gt_masks: Sequence[BoolMask],
    thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> DetectionMetrics:
    """MIoU (+ std) and object P/R/F1 from binary masks at the same resolution.

    Raises:
        ValueError: if the inputs are empty or of different lengths.
    """
    if len(pred_masks) != len(gt_masks) or not gt_masks:
        raise ValueError("need equally many, non-zero predicted and ground-truth masks")
    return detection_metrics(
        [mask_iou(p, g) for p, g in zip(pred_masks, gt_masks, strict=True)],
        [oriented_box_from_mask(m) for m in pred_masks],
        [oriented_box_from_mask(m) for m in gt_masks],
        thresholds,
    )


def detection_metrics(
    ious: Sequence[float],
    pred_boxes: Sequence[Quad | None],
    gt_boxes: Sequence[Quad | None],
    thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> DetectionMetrics:
    """``summarize_detection`` from per-image pixel IoUs and oriented boxes.

    Lets evaluators stream over large test sets without keeping every mask in memory.

    Raises:
        ValueError: if the inputs are empty or of different lengths.
    """
    if not len(ious) == len(pred_boxes) == len(gt_boxes) or not ious:
        raise ValueError("need equally many, non-zero IoUs and boxes")
    values = np.asarray(ious, dtype=np.float64)
    precision, recall, f1 = object_prf(pred_boxes, gt_boxes, thresholds)
    return DetectionMetrics(
        n_images=len(values),
        miou=float(values.mean()),
        miou_std=float(values.std()),
        precision=precision,
        recall=recall,
        f1=f1,
    )
