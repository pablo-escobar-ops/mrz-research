import cv2
import numpy as np
import pytest

from mrz.geometry.block import block_candidates, order_block, polygon_area, rotate_180
from mrz.geometry.lines import lines_for_aspect, split_lines
from mrz.geometry.quads import as_quad, project, rasterize, rect_to_quad
from mrz.geometry.rectify import quad_size

TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]
TD1 = [
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
]
PITCH = 28


def _render(lines: list[str]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """White page with dark MRZ-like text; returns image, block quad and line centres (y)."""
    image = np.full((60 + PITCH * len(lines) + 60, 900, 3), 235, np.uint8)
    centres, boxes = [], []
    for i, text in enumerate(lines):
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        baseline_y = 80 + i * PITCH
        cv2.putText(image, text, (40, baseline_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
        centres.append(baseline_y - h / 2)
        boxes.append((40, baseline_y - h, w, h))
    x0 = min(b[0] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y0 = boxes[0][1] - 6
    y1 = boxes[-1][1] + boxes[-1][3] + 6
    return image, rect_to_quad(x0, y0, x1 - x0, y1 - y0), centres


def test_order_block_upright_from_any_order() -> None:
    rect = rect_to_quad(10, 20, 300, 40)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        np.testing.assert_allclose(order_block(rect[perm]), rect)


def test_order_block_tilted_and_upside_down() -> None:
    angle = np.deg2rad(20)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = rect_to_quad(-150, -20, 300, 40) @ rot.T + 200
    np.testing.assert_allclose(order_block(tilted[::-1]), tilted)
    # A block rotated by 180 degrees is still read with its top edge running left to right.
    np.testing.assert_allclose(order_block(rotate_180(tilted)), tilted)
    np.testing.assert_allclose(rotate_180(rotate_180(tilted)), tilted)


def test_polygon_area() -> None:
    assert polygon_area(rect_to_quad(0, 0, 30, 10)) == pytest.approx(300.0)


def test_block_candidates_recovers_a_perspective_quad() -> None:
    quad = as_quad([[50, 60], [450, 40], [460, 120], [55, 130]])
    candidates = block_candidates(rasterize([quad], 500, 200))
    assert candidates.failure is None
    assert candidates.quad is not None and candidates.rotated is not None
    np.testing.assert_allclose(candidates.quad, quad, atol=2.0)
    assert polygon_area(candidates.rotated) >= polygon_area(candidates.quad)


def test_block_candidates_keeps_the_largest_component() -> None:
    big = rect_to_quad(100, 100, 200, 30)
    mask = rasterize([big, rect_to_quad(10, 10, 20, 5)], 400, 200)
    candidates = block_candidates(mask)
    assert candidates.quad is not None
    np.testing.assert_allclose(candidates.quad, big, atol=1.0)


def test_block_candidates_empty_and_tiny() -> None:
    assert block_candidates(np.zeros((50, 50), bool)).failure == "empty_mask"
    mask = rasterize([rect_to_quad(10, 10, 3, 3)], 50, 50)
    assert block_candidates(mask, min_area=100).failure == "empty_mask"


def test_scaled_maps_pixel_centres() -> None:
    candidates = block_candidates(rasterize([rect_to_quad(10, 10, 40, 10)], 100, 50))
    full = candidates.scaled(4.0, 4.0)
    assert full.quad is not None and candidates.quad is not None
    np.testing.assert_allclose(full.quad, (candidates.quad + 0.5) * 4 - 0.5)


def test_lines_for_aspect() -> None:
    assert lines_for_aspect(7.5) == 2
    assert lines_for_aspect(7.49) == 3


@pytest.mark.parametrize(("lines", "expected"), [(TD3, 2), (TD1, 3)])
def test_split_lines_finds_and_refines_lines(lines: list[str], expected: int) -> None:
    image, block, centres = _render(lines)
    split = split_lines(image, block)
    assert split.n_lines == expected
    assert all(split.refined)
    for quad, centre in zip(split.quads, centres, strict=True):
        assert quad.mean(axis=0)[1] == pytest.approx(centre, abs=3.0)
        width, height = quad_size(quad)
        assert width == pytest.approx(quad_size(block)[0], rel=1e-6)
        assert 0.3 * PITCH < height < PITCH


def test_split_lines_follows_a_rotated_block() -> None:
    image, block, centres = _render(TD3)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderValue=(235, 235, 235))
    homography = np.vstack([matrix, [0, 0, 1]])
    split = split_lines(rotated, project(block, homography))
    assert split.n_lines == 2 and all(split.refined)
    expected = project(np.array([[block[:, 0].mean(), c] for c in centres]), homography)
    np.testing.assert_allclose([q.mean(axis=0) for q in split.quads], expected, atol=3.0)


def test_split_lines_falls_back_to_equidistant_bands_on_blank_blocks() -> None:
    image = np.full((200, 900, 3), 200, np.uint8)
    split = split_lines(image, rect_to_quad(40, 50, 800, 80))
    assert split.n_lines == 2
    assert split.refined == (False, False)
    np.testing.assert_allclose([q.mean(axis=0)[1] for q in split.quads], [70, 110], atol=0.5)


def test_split_lines_rejects_degenerate_blocks() -> None:
    with pytest.raises(ValueError):
        split_lines(np.zeros((10, 10, 3), np.uint8), rect_to_quad(0, 0, 5, 0.5))
    with pytest.raises(ValueError):
        split_lines(np.zeros((10, 10, 3), np.uint8), rect_to_quad(0, 0, 8, 4), n_lines=0)


def test_split_lines_forced_line_count_overrides_the_aspect_rule() -> None:
    # A TD3 block seen under strong foreshortening: aspect below 7.5, so the paper's rule says 3.
    image, block, centres = _render(TD3)
    squeezed = cv2.resize(image, None, fx=0.55, fy=1.0, interpolation=cv2.INTER_AREA)
    squeezed_block = block * np.array([0.55, 1.0])
    assert split_lines(squeezed, squeezed_block).n_lines == 3
    split = split_lines(squeezed, squeezed_block, n_lines=2)
    assert split.n_lines == 2 and all(split.refined)
    np.testing.assert_allclose([q.mean(axis=0)[1] for q in split.quads], centres, atol=3.0)


def test_block_candidates_recovers_corners_of_a_rounded_mask() -> None:
    quad = as_quad([[60, 70], [540, 40], [550, 140], [65, 160]])
    mask = rasterize([quad], 600, 220)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    rounded = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # detector-like rounded corners
    candidates = block_candidates(rounded)
    assert candidates.quad is not None
    np.testing.assert_allclose(candidates.quad, quad, atol=2.0)
