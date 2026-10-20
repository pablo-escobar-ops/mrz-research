import numpy as np
import pytest

from mrz.geometry.quads import as_quad, rect_to_quad
from mrz.geometry.rectify import quad_size, rectify


def _gradient_image() -> np.ndarray:
    ys, xs = np.mgrid[0:200, 0:400]
    return np.stack([xs % 256, ys % 256, (xs + ys) % 256], axis=2).astype(np.uint8)


def test_quad_size() -> None:
    assert quad_size(rect_to_quad(10, 20, 300, 30)) == (300.0, 30.0)


def test_axis_aligned_rectify_is_a_crop() -> None:
    image = _gradient_image()
    result = rectify(image, rect_to_quad(100, 50, 200, 20), line_height=20)
    assert result.image.shape == (20, 200, 3)
    assert result.inner_box == (0.0, 0.0, 200.0, 20.0)
    np.testing.assert_allclose(
        result.image[2:-2, 2:-2].astype(int), image[52:68, 102:298].astype(int), atol=1
    )


def test_padding_and_scaling() -> None:
    result = rectify(_gradient_image(), rect_to_quad(100, 50, 200, 20), 40, pad_x=0.5, pad_y=0.25)
    # Line becomes 40 px tall and 400 px wide; padding 20 px left/right, 10 px top/bottom.
    assert result.image.shape == (60, 440, 3)
    assert result.inner_box == (20.0, 10.0, 420.0, 50.0)


def test_rotated_quad_is_uprighted() -> None:
    image = np.zeros((300, 300), np.uint8)
    image[100:120, 50:250] = 255  # a bright horizontal bar
    # The same bar described upside down (TL at the bottom right): output must still be filled.
    quad = as_quad([[250, 120], [50, 120], [50, 100], [250, 100]])
    result = rectify(image, quad, line_height=20)
    assert result.image.shape == (20, 200)
    assert result.image[3:-3, 3:-3].min() == 255


def test_degenerate_quad_raises() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        rectify(_gradient_image(), rect_to_quad(10, 10, 0.5, 20), 20)
    with pytest.raises(ValueError, match="line_height"):
        rectify(_gradient_image(), rect_to_quad(10, 10, 50, 20), 0)
