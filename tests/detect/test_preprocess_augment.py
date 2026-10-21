import cv2
import numpy as np
import pytest

from mrz.detect.augment import DetAugConfig, augment_sample, random_canvas_transform, render_sample
from mrz.detect.preprocess import fit, letterbox, to_source
from mrz.eval.seg_metrics import mask_iou
from mrz.geometry.quads import project, rasterize, rect_to_quad

_NO_PHOTOMETRIC = {"p_color": 0.0, "p_motion_blur": 0.0, "p_jpeg": 0.0, "p_stripes": 0.0}


def test_fit_landscape_and_portrait() -> None:
    wide = fit(640, 360, 518)
    assert (wide.width, wide.height, wide.offset_x, wide.offset_y) == (518, 291, 0, 113)
    tall = fit(360, 640, 384)
    assert (tall.width, tall.height, tall.offset_x, tall.offset_y) == (216, 384, 84, 0)
    corners = project(rect_to_quad(0, 0, 640, 360), wide.matrix())
    np.testing.assert_allclose(corners, [[0, 113], [518, 113], [518, 404], [0, 404]])
    with pytest.raises(ValueError):
        fit(0, 10, 518)


def test_letterbox_places_the_image_and_pads_with_zero() -> None:
    image = np.full((360, 640, 3), 200, np.uint8)
    out, box = letterbox(image, 518)
    assert out.shape == (518, 518, 3)
    assert (out[: box.offset_y] == 0).all() and (out[box.offset_y + box.height :] == 0).all()
    assert (out[box.offset_y : box.offset_y + box.height] == 200).all()


def test_to_source_inverts_the_letterbox() -> None:
    quad = rect_to_quad(60, 250, 520, 70)
    gt = rasterize([quad], 640, 360) > 0
    box = fit(640, 360, 518)
    prob = rasterize([project(quad, box.matrix())], 518, 518).astype(np.float32) / 255
    back = to_source(prob, box) >= 0.5
    assert back.shape == (360, 640)
    assert mask_iou(back, gt) > 0.97
    with pytest.raises(ValueError):
        to_source(np.zeros((10, 10)), box)


def test_render_sample_without_augmentation_matches_the_letterbox() -> None:
    image = np.full((360, 640, 3), 90, np.uint8)
    quad = rect_to_quad(60, 250, 520, 70)
    warped, mask = render_sample(image, quad, 518)
    boxed, box = letterbox(image, 518)
    assert np.abs(warped.astype(int) - boxed.astype(int)).max() <= 1
    expected = rasterize([project(quad, box.matrix())], 518, 518) > 0
    assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 1}
    assert mask_iou(mask > 0, expected) > 0.99


def test_mask_is_clipped_to_the_visible_image() -> None:
    image = np.full((360, 640, 3), 90, np.uint8)
    quad = rect_to_quad(400, 300, 400, 100)  # extends beyond the right and bottom edges
    _, mask = render_sample(image, quad, 518)
    box = fit(640, 360, 518)
    assert mask[:, box.offset_x + box.width :].sum() == 0
    assert mask[box.offset_y + box.height :].sum() == 0
    assert mask.sum() > 0


@pytest.mark.parametrize("seed", range(5))
def test_augmented_mask_follows_the_image(seed: int) -> None:
    # A white MRZ-like rectangle on black: after any geometric augmentation, the bright pixels
    # of the warped image and the mask must coincide.
    image = np.zeros((360, 640, 3), np.uint8)
    quad = rect_to_quad(60, 250, 520, 70)
    cv2.fillPoly(image, [np.round(quad).astype(np.int32)], (255, 255, 255))
    config = DetAugConfig(p_rotate=1.0, p_zoom_out=1.0, p_perspective=1.0, **_NO_PHOTOMETRIC)
    warped, mask = augment_sample(image, quad, 518, config, np.random.default_rng(seed))
    bright = warped[..., 0] > 127
    if mask.sum() > 0:
        assert mask_iou(bright, mask > 0) > 0.95


def test_augmentation_is_seeded_and_photometric_keeps_the_mask() -> None:
    image = np.random.default_rng(0).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    quad = rect_to_quad(60, 250, 520, 70)
    config = DetAugConfig(p_color=1.0, p_motion_blur=1.0, p_jpeg=1.0, p_stripes=1.0)
    a = augment_sample(image, quad, 384, config, np.random.default_rng(3))
    b = augment_sample(image, quad, 384, config, np.random.default_rng(3))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    geometric_only = DetAugConfig(**_NO_PHOTOMETRIC)
    c = augment_sample(image, quad, 384, geometric_only, np.random.default_rng(3))
    np.testing.assert_array_equal(a[1], c[1])  # same geometric draws -> same target
    assert a[0].shape == (384, 384, 3) and a[0].dtype == np.uint8


def test_identity_transform_when_all_probabilities_are_zero() -> None:
    config = DetAugConfig(
        p_rotate=0.0, p_rot90=0.0, p_zoom_out=0.0, max_shift=0.0, p_perspective=0.0
    )
    matrix = random_canvas_transform(518, config, np.random.default_rng(0))
    np.testing.assert_allclose(matrix, np.eye(3), atol=1e-9)
