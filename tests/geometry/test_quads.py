import numpy as np
import pytest

from mrz.geometry.quads import (
    as_quad,
    homography,
    image_quad,
    is_inside,
    line_block,
    order_lines,
    project,
    rasterize,
    rect_to_quad,
    rect_to_quad_ccw,
    scale,
    union_rect,
)


def test_as_quad_validates_shape() -> None:
    assert as_quad([[0, 0], [1, 0], [1, 1], [0, 1]]).shape == (4, 2)
    with pytest.raises(ValueError):
        as_quad([[0, 0], [1, 0], [1, 1]])


def test_rect_to_quad_order() -> None:
    np.testing.assert_allclose(rect_to_quad(1, 2, 3, 4), [[1, 2], [4, 2], [4, 6], [1, 6]])


def test_homography_maps_corners_and_midpoints() -> None:
    src = image_quad(100, 50)
    dst = as_quad([[10, 10], [210, 20], [200, 130], [5, 110]])
    matrix = homography(src, dst)
    np.testing.assert_allclose(project(src, matrix), dst, atol=1e-6)
    # Identity for equal quads
    np.testing.assert_allclose(project(np.array([[25.0, 10.0]]), homography(src, src)), [[25, 10]])


def test_scaling_homography() -> None:
    matrix = homography(image_quad(100, 100), image_quad(200, 300))
    np.testing.assert_allclose(project(np.array([[50.0, 50.0]]), matrix), [[100, 150]])


def test_union_rect_with_padding() -> None:
    quad = union_rect([rect_to_quad(10, 100, 500, 20), rect_to_quad(12, 140, 498, 20)], pad_y=5)
    np.testing.assert_allclose(quad, [[10, 95], [510, 95], [510, 165], [10, 165]])


def test_is_inside() -> None:
    assert is_inside(rect_to_quad(0, 0, 10, 10), 10, 10)
    assert not is_inside(rect_to_quad(-1, 0, 10, 10), 10, 10)
    assert not is_inside(rect_to_quad(1, 1, 8, 8), 10, 10, margin=2)


def test_scale() -> None:
    np.testing.assert_allclose(scale(rect_to_quad(0, 0, 10, 10), 0.5)[2], [5, 5])
    np.testing.assert_allclose(scale(rect_to_quad(0, 0, 10, 10), 0.5, 2.0)[2], [5, 20])


def test_rasterize() -> None:
    mask = rasterize([rect_to_quad(2, 2, 4, 3)], width=10, height=8)
    assert mask.shape == (8, 10)
    assert mask.dtype == np.uint8
    assert mask[3, 3] == 255
    assert mask[0, 0] == 0


def test_line_block_matches_union_rect_for_horizontal_lines() -> None:
    quads = [rect_to_quad(10, 100, 500, 20), rect_to_quad(12, 140, 498, 20)]
    np.testing.assert_allclose(line_block(quads, pad=5), union_rect(quads, pad_y=5), atol=1e-9)


def test_vertical_lines_read_bottom_to_top() -> None:
    first, second = rect_to_quad_ccw(100, 50, 40, 900), rect_to_quad_ccw(160, 50, 40, 900)
    np.testing.assert_allclose(first[0], [100, 950])  # text top-left = rect bottom-left
    assert order_lines([second, first]) == [1, 0]  # left line comes first (it is "on top")
    block = line_block([first, second], pad=10)
    # Reading frame: along = up (-y), down = +x; padding widens the block horizontally.
    np.testing.assert_allclose(block, [[90, 950], [90, 50], [210, 50], [210, 950]], atol=1e-9)
