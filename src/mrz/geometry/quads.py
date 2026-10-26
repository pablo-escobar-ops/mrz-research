"""Quadrilateral helpers shared by dataset preparation and the inference pipeline.

A quad is a ``(4, 2)`` float array of ``[x, y]`` points ordered top-left, top-right,
bottom-right, bottom-left *in the document's own frame* (so for an upside-down document the
"top-left" point may appear at the bottom right of the image).
"""

from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt

Quad = npt.NDArray[np.float64]  # (4, 2)
Homography = npt.NDArray[np.float64]  # (3, 3)


def as_quad(points: Sequence[Sequence[float]] | npt.NDArray[np.floating]) -> Quad:
    """Validate and convert four ``[x, y]`` points into a ``(4, 2)`` float64 array.

    Raises:
        ValueError: if the input does not hold exactly four 2-D points.
    """
    quad = np.asarray(points, dtype=np.float64)
    if quad.shape != (4, 2):
        raise ValueError(f"expected 4 points of shape (4, 2), got {quad.shape}")
    return quad


def rect_to_quad(x: float, y: float, width: float, height: float) -> Quad:
    """Axis-aligned rectangle (top-left corner + size) as a quad."""
    return as_quad([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])


def image_quad(width: float, height: float) -> Quad:
    """Quad covering a whole ``width x height`` image."""
    return rect_to_quad(0.0, 0.0, width, height)


def homography(src: Quad, dst: Quad) -> Homography:
    """Perspective transform mapping the four ``src`` points onto ``dst``."""
    matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    return np.asarray(matrix, dtype=np.float64)


def project(points: npt.NDArray[np.floating], matrix: Homography) -> npt.NDArray[np.float64]:
    """Apply a homography to an ``(N, 2)`` array of points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return np.asarray(cv2.perspectiveTransform(pts, matrix), dtype=np.float64).reshape(-1, 2)


def union_rect(quads: Sequence[Quad], pad_y: float = 0.0) -> Quad:
    """Axis-aligned bounding quad of several quads, padded vertically by ``pad_y`` pixels.

    Intended for template coordinates, where MRZ lines are axis-aligned.
    """
    points = np.concatenate([np.asarray(q, dtype=np.float64) for q in quads])
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return rect_to_quad(x0, y0 - pad_y, x1 - x0, (y1 - y0) + 2 * pad_y)


def rect_to_quad_ccw(x: float, y: float, width: float, height: float) -> Quad:
    """Rectangle holding text rotated 90 degrees counter-clockwise (reading bottom to top).

    The quad is ordered in the text's frame: its top-left corner is the rectangle's
    bottom-left corner.
    """
    return as_quad([[x, y + height], [x, y], [x + width, y], [x + width, y + height]])


def reading_axes(quad: Quad) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Unit vectors along a quad's text direction (TL->TR) and its downward direction (TL->BL)."""
    q = as_quad(quad)
    along = (q[1] - q[0]) + (q[2] - q[3])
    down = (q[3] - q[0]) + (q[2] - q[1])
    return along / np.linalg.norm(along), down / np.linalg.norm(down)


def order_lines(quads: Sequence[Quad]) -> list[int]:
    """Indices of ``quads`` sorted top to bottom in the reading frame of the first quad."""
    _, down = reading_axes(quads[0])
    return sorted(range(len(quads)), key=lambda i: float(as_quad(quads[i]).mean(axis=0) @ down))


def line_block(quads: Sequence[Quad], pad: float = 0.0) -> Quad:
    """Bounding quad of text lines in their own reading frame, padded by ``pad`` px above/below.

    For horizontal lines this equals ``union_rect(quads, pad_y=pad)``; it also handles rotated
    text (e.g. a vertical MRZ on a portrait template), keeping TL, TR, BR, BL in reading order.
    """
    along, down = reading_axes(quads[0])
    points = np.concatenate([as_quad(q) for q in quads])
    a, d = points @ along, points @ down
    a0, a1 = float(np.min(a)), float(np.max(a))
    d0, d1 = float(np.min(d)) - pad, float(np.max(d)) + pad
    corners = [(a0, d0), (a1, d0), (a1, d1), (a0, d1)]
    return as_quad(np.array([ca * along + cd * down for ca, cd in corners]))


def is_inside(quad: Quad, width: float, height: float, margin: float = 0.0) -> bool:
    """True if every point of ``quad`` lies inside the image (shrunk by ``margin`` pixels)."""
    xs, ys = quad[:, 0], quad[:, 1]
    return bool(
        np.all(xs >= margin)
        and np.all(xs <= width - margin)
        and np.all(ys >= margin)
        and np.all(ys <= height - margin)
    )


def scale(quad: Quad, factor_x: float, factor_y: float | None = None) -> Quad:
    """Scale quad coordinates (e.g. after resizing the image)."""
    return as_quad(quad * np.array([factor_x, factor_x if factor_y is None else factor_y]))


def rasterize(quads: Sequence[Quad], width: int, height: int) -> npt.NDArray[np.uint8]:
    """Binary ``(height, width)`` uint8 mask (0/255) with the given quads filled."""
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons = [np.round(q).astype(np.int32) for q in quads]
    cv2.fillPoly(mask, polygons, 255)
    return mask
