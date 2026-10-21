import numpy as np
import pytest

from mrz.eval.seg_metrics import (
    detection_metrics,
    largest_component,
    mask_iou,
    object_prf,
    oriented_box_from_mask,
    polygon_iou,
    summarize_detection,
)


def _rect_mask(shape: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _square(x0: float, y0: float, size: float) -> np.ndarray:
    return np.array(
        [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]], dtype=np.float32
    )


def test_mask_iou() -> None:
    a = _rect_mask((10, 10), 0, 10, 0, 5)  # 50 px
    b = _rect_mask((10, 10), 0, 10, 0, 10)  # 100 px
    assert mask_iou(a, b) == pytest.approx(0.5)
    empty = np.zeros((10, 10), dtype=bool)
    assert mask_iou(empty, empty) == 1.0
    assert mask_iou(a, empty) == 0.0
    with pytest.raises(ValueError):
        mask_iou(a, np.zeros((5, 5), dtype=bool))


def test_largest_component_keeps_biggest_blob() -> None:
    mask = _rect_mask((20, 20), 0, 2, 0, 2) | _rect_mask((20, 20), 10, 20, 10, 20)
    kept = largest_component(mask)
    assert kept.sum() == 100
    assert not kept[0, 0]
    assert largest_component(np.zeros((5, 5), dtype=bool)).sum() == 0


def test_polygon_iou() -> None:
    assert polygon_iou(_square(0, 0, 10), _square(0, 0, 10)) == pytest.approx(1.0)
    assert polygon_iou(_square(0, 0, 10), _square(5, 0, 10)) == pytest.approx(50 / 150)
    assert polygon_iou(_square(0, 0, 10), _square(20, 20, 10)) == pytest.approx(0.0)


def test_oriented_box_from_mask() -> None:
    box = oriented_box_from_mask(_rect_mask((50, 50), 10, 20, 5, 45))
    assert box is not None
    assert box.shape == (4, 2)
    assert oriented_box_from_mask(np.zeros((5, 5), dtype=bool)) is None


def test_object_prf_hand_computed() -> None:
    gt = [_square(0, 0, 10), _square(0, 0, 10), _square(0, 0, 10), None]
    pred = [
        _square(0, 0, 10),  # IoU 1.0 -> TP at all thresholds
        _square(2, 0, 10),  # IoU 80/120 = 0.667 -> TP at 0.50..0.65 (4 of 7)
        None,  # miss
        _square(0, 0, 10),  # false positive
    ]
    p, r, f1 = object_prf(pred, gt)
    tps = [2, 2, 2, 2, 1, 1, 1]
    assert p == pytest.approx(sum(tp / 3 for tp in tps) / 7)
    assert r == pytest.approx(sum(tp / 3 for tp in tps) / 7)
    assert f1 == pytest.approx(p)


def test_summarize_detection() -> None:
    gt = [_rect_mask((40, 40), 10, 20, 0, 40)] * 2
    pred = [gt[0], _rect_mask((40, 40), 10, 20, 0, 20)]
    m = summarize_detection(pred, gt)
    assert m.n_images == 2
    assert m.miou == pytest.approx(0.75)
    assert m.miou_std == pytest.approx(0.25)
    assert 0.0 < m.f1 < 1.0
    with pytest.raises(ValueError):
        summarize_detection([], [])


def test_detection_metrics_matches_summarize_detection() -> None:
    gt = [_rect_mask((20, 20), 2, 8, 2, 18), _rect_mask((20, 20), 10, 14, 0, 20)]
    pred = [_rect_mask((20, 20), 2, 8, 2, 16), np.zeros((20, 20), dtype=bool)]
    expected = summarize_detection(pred, gt)
    actual = detection_metrics(
        [mask_iou(p, g) for p, g in zip(pred, gt, strict=True)],
        [oriented_box_from_mask(m) for m in pred],
        [oriented_box_from_mask(m) for m in gt],
    )
    assert actual == expected
    assert actual.miou == pytest.approx((84 / 96 + 0.0) / 2)  # 6x14 of 6x16; missed image
    with pytest.raises(ValueError):
        detection_metrics([], [], [])
