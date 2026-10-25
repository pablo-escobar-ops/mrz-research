"""Perspective rectification of a quad region into an upright, fixed-height crop.

Used for OCR line crops (training cache, evaluation) and by the inference pipeline. Padding is
expressed in units of the quad's own height and is applied in the quad's frame, so a padded crop
of a tilted or perspective-distorted line stays aligned with the line.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from mrz.geometry.quads import Homography, Quad, as_quad


@dataclass(frozen=True, slots=True)
class Rectified:
    """A rectified crop and where the (unpadded) quad landed inside it.

    Attributes:
        image: ``(H, W, C)`` or ``(H, W)`` uint8 crop.
        inner_box: ``(x0, y0, x1, y1)`` of the original quad in crop pixels.
        matrix: ``(3, 3)`` homography from source pixels to crop pixels.
    """

    image: npt.NDArray[np.uint8]
    inner_box: tuple[float, float, float, float]
    matrix: Homography


def quad_size(quad: Quad) -> tuple[float, float]:
    """Mean ``(width, height)`` of a quad from its opposite edge lengths."""
    q = as_quad(quad)
    width = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    height = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(width), float(height)


def rectify(
    image: npt.NDArray[np.uint8],
    quad: Quad,
    line_height: int,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
) -> Rectified:
    """Warp ``quad`` (TL, TR, BR, BL) to an upright crop where the quad is ``line_height`` tall.

    Args:
        image: Source image, ``(H, W, C)`` or ``(H, W)`` uint8.
        quad: Region to rectify, ordered in its own frame.
        line_height: Height in pixels that the quad itself gets in the output.
        pad_x: Extra context left and right, in units of the quad height.
        pad_y: Extra context above and below, in units of the quad height.

    Returns:
        The crop (aspect ratio of the quad preserved) and the quad's box inside it. Pixels
        outside the source image are filled by edge replication.

    Raises:
        ValueError: for a degenerate quad or non-positive ``line_height``.
    """
    if line_height <= 0:
        raise ValueError(f"line_height must be positive, got {line_height}")
    q = as_quad(quad)
    width, height = quad_size(q)
    if width < 1.0 or height < 1.0:
        raise ValueError(f"degenerate quad of size {width:.1f} x {height:.1f}")
    inner_w = line_height * width / height
    x0, y0 = pad_x * line_height, pad_y * line_height
    out_w = max(1, round(inner_w + 2 * x0))
    out_h = max(1, round(line_height + 2 * y0))
    dst = np.array(
        [[x0, y0], [x0 + inner_w, y0], [x0 + inner_w, y0 + line_height], [x0, y0 + line_height]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    crop = cv2.warpPerspective(
        image, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return Rectified(
        image=np.asarray(crop, dtype=np.uint8),
        inner_box=(x0, y0, x0 + inner_w, y0 + line_height),
        matrix=np.asarray(matrix, dtype=np.float64),
    )
