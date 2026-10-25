"""MRZ block extraction from a detector mask (paper, Sec. II-D, stage ii).

The largest connected component of the thresholded mask is the MRZ block. Two candidate quads
are derived from it, both ordered TL, TR, BR, BL in the block's reading frame:

* ``quad``: the component's convex hull simplified by ``approxPolyDP`` to exactly four corners
  (perspective-correct; the paper's primary path). ``None`` if no tolerance yields four
  corners, or if the polygon disagrees with the component's area.
* ``rotated``: the minimum-area rotated rectangle (the paper's fallback).

Reading frame: the text runs along the block's longer edges. Of the two long edges, the one
running more to the right (``+x``) in the image is the top edge, so an upright or tilted block
is read correctly. A block rotated by 180 degrees (or a vertical one, which is ambiguous) is
read upside down; the pipeline can retry with ``rotate_180`` (NOT IN PAPER).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from mrz.geometry.quads import Quad, as_quad

# approxPolyDP tolerances, as fractions of the hull perimeter, tried in order (NOT IN PAPER).
DEFAULT_EPSILONS = (0.01, 0.02, 0.03, 0.05, 0.08)
# A 4-corner polygon is rejected if its area differs from the component's by more than this.
DEFAULT_MAX_AREA_DEVIATION = 0.25


@dataclass(frozen=True, slots=True)
class BlockCandidates:
    """Candidate block quads from one mask, in mask pixel coordinates.

    Attributes:
        quad: Four-corner polygon of the component, or ``None``.
        rotated: Minimum-area rotated rectangle, or ``None`` if the mask is empty.
        area: Pixel area of the largest component (0 if none).
        failure: Why there is no candidate at all (``"empty_mask"``), else ``None``.
    """

    quad: Quad | None
    rotated: Quad | None
    area: int
    failure: str | None = None

    def scaled(self, factor_x: float, factor_y: float) -> "BlockCandidates":
        """Candidates mapped to an image ``factor`` times larger (pixel-centre convention)."""
        return BlockCandidates(
            quad=None if self.quad is None else _scale_points(self.quad, factor_x, factor_y),
            rotated=None
            if self.rotated is None
            else _scale_points(self.rotated, factor_x, factor_y),
            area=round(self.area * factor_x * factor_y),
            failure=self.failure,
        )


def _scale_points(quad: Quad, factor_x: float, factor_y: float) -> Quad:
    factors = np.array([factor_x, factor_y])
    return as_quad((quad + 0.5) * factors - 0.5)


def order_block(points: npt.NDArray[np.floating]) -> Quad:
    """Order four corners of a convex block as TL, TR, BR, BL in its reading frame.

    Args:
        points: ``(4, 2)`` corners in any order.
    """
    pts = as_quad(points)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]  # clockwise on screen (y points down)
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    first = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    # Of the two long edges, the top one runs left to right (ties: the one running upwards).
    start = max((first, first + 2), key=lambda i: (round(float(edges[i, 0]), 6), -edges[i, 1]))
    return as_quad(np.roll(pts, -start, axis=0))


def rotate_180(quad: Quad) -> Quad:
    """The same quad read upside down (TL <-> BR, TR <-> BL)."""
    return as_quad(np.roll(as_quad(quad), 2, axis=0))


def polygon_area(quad: Quad) -> float:
    """Area of a simple polygon (shoelace formula)."""
    x, y = quad[:, 0], quad[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def block_candidates(
    mask: npt.NDArray[np.bool_] | npt.NDArray[np.uint8],
    min_area: int = 1,
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    max_area_deviation: float = DEFAULT_MAX_AREA_DEVIATION,
) -> BlockCandidates:
    """Quad and rotated-box candidates of the largest component of a binary mask.

    Args:
        mask: ``(H, W)`` binary mask (bool, or uint8 with non-zero foreground).
        min_area: Components smaller than this many pixels count as no detection.
        epsilons: ``approxPolyDP`` tolerances (fractions of the hull perimeter), tried in order.
        max_area_deviation: Maximum relative area difference between the 4-corner polygon and
            the component for the polygon to be accepted.
    """
    binary = (np.asarray(mask, dtype=np.uint8) != 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return BlockCandidates(None, None, 0, "empty_mask")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[largest, cv2.CC_STAT_AREA])
    if area < min_area:
        return BlockCandidates(None, None, area, "empty_mask")
    component = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    rotated = order_block(np.asarray(cv2.boxPoints(cv2.minAreaRect(contour)), np.float64))

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, closed=True)
    quad: Quad | None = None
    for eps in epsilons:
        approx = cv2.approxPolyDP(hull, eps * perimeter, closed=True)
        if len(approx) == 4:
            corners = order_block(approx.reshape(4, 2).astype(np.float64))
            candidate = refine_corners(contour.reshape(-1, 2).astype(np.float64), corners)
            if abs(polygon_area(candidate) - area) <= max_area_deviation * area:
                quad = candidate
            break
        if len(approx) < 4:
            break
    return BlockCandidates(quad, rotated, area)


def refine_corners(
    points: npt.NDArray[np.float64], corners: Quad, trim: float = 0.15, max_shift: float = 0.25
) -> Quad:
    """Sub-pixel corners: intersect lines fitted to the contour points along each edge.

    ``approxPolyDP`` corners lie on contour points, which cuts rounded mask corners inwards.
    Each contour point is assigned to the nearest edge of ``corners``. Points within ``trim``
    of an edge's ends are ignored, a line is fitted to the rest (Huber loss), and adjacent
    lines are intersected. A corner that would move by more than ``max_shift`` of its shorter
    adjacent edge keeps its original position (NOT IN PAPER).

    Args:
        points: ``(N, 2)`` contour points.
        corners: Approximate corners, TL, TR, BR, BL.
        trim: Fraction of each edge length excluded at both ends.
        max_shift: Maximum corner displacement, as a fraction of the shorter adjacent edge.
    """
    q = as_quad(corners)
    starts, ends = q, np.roll(q, -1, axis=0)
    vectors = ends - starts
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < 1e-6):
        return q
    # Position along each edge (0..1) and distance to it, for every point.
    rel = points[:, None, :] - starts[None]
    t = np.einsum("nkd,kd->nk", rel, vectors) / lengths**2
    closest = starts[None] + np.clip(t, 0, 1)[..., None] * vectors[None]
    distance = np.linalg.norm(points[:, None, :] - closest, axis=2)
    nearest = np.argmin(distance, axis=1)
    lines = []
    for k in range(4):
        selected = points[(nearest == k) & (t[:, k] > trim) & (t[:, k] < 1 - trim)]
        if len(selected) < 2:
            return q
        vx, vy, x0, y0 = cv2.fitLine(selected.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01)
        lines.append(
            (np.array([float(x0[0]), float(y0[0])]), np.array([float(vx[0]), float(vy[0])]))
        )
    refined = q.copy()
    for k in range(4):  # corner k joins edge k-1 (ending at it) and edge k (starting at it)
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-6:
            continue
        diff = p2 - p1
        point = p1 + d1 * (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        if np.linalg.norm(point - q[k]) <= max_shift * min(lengths[k - 1], lengths[k]):
            refined[k] = point
    return as_quad(refined)
