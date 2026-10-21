"""Detector input preprocessing (NumPy/OpenCV only; mirrored by the mobile apps).

Paper, Sec. II-B: square inputs (518 x 518 RGB for DINOv2-S, 384 x 384 gray for the U-Net); the
predicted mask is thresholded and mapped back to the original resolution. NOT IN PAPER: how a
non-square photo is fit into the square input. We letterbox: scale the longer side to the input
size, keep the aspect ratio, centre the image and pad with 0. Normalisation (and the gray
conversion of the U-Net) happens inside the models, so every detector takes raw RGB in
``[0, 255]`` and the mobile apps only letterbox.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from mrz.geometry.quads import Homography


@dataclass(frozen=True, slots=True)
class Letterbox:
    """Placement of a ``src_width x src_height`` image inside a ``size x size`` input.

    Attributes:
        src_width: Source image width.
        src_height: Source image height.
        size: Side of the square model input.
        width: Width of the resized image inside the input.
        height: Height of the resized image inside the input.
        offset_x: Left padding in input pixels.
        offset_y: Top padding in input pixels.
    """

    src_width: int
    src_height: int
    size: int
    width: int
    height: int
    offset_x: int
    offset_y: int

    def matrix(self) -> Homography:
        """``(3, 3)`` transform from source pixel coordinates to input pixel coordinates."""
        return np.array(
            [
                [self.width / self.src_width, 0.0, self.offset_x],
                [0.0, self.height / self.src_height, self.offset_y],
                [0.0, 0.0, 1.0],
            ]
        )


def fit(src_width: int, src_height: int, size: int) -> Letterbox:
    """Letterbox geometry of a ``src_width x src_height`` image in a ``size x size`` input.

    Raises:
        ValueError: for non-positive sizes.
    """
    if min(src_width, src_height, size) <= 0:
        raise ValueError(f"invalid sizes: {src_width} x {src_height} into {size}")
    scale = size / max(src_width, src_height)
    width = min(size, max(1, round(src_width * scale)))
    height = min(size, max(1, round(src_height * scale)))
    return Letterbox(
        src_width, src_height, size, width, height, (size - width) // 2, (size - height) // 2
    )


def letterbox(image: npt.NDArray[np.uint8], size: int) -> tuple[npt.NDArray[np.uint8], Letterbox]:
    """Resize ``image`` into a ``size x size`` canvas (aspect kept, centred, padding 0).

    Args:
        image: ``(H, W, 3)`` uint8 RGB.
        size: Side of the square model input.

    Returns:
        ``(size, size, 3)`` uint8 and the placement.
    """
    h, w = image.shape[:2]
    box = fit(w, h, size)
    interpolation = cv2.INTER_AREA if box.width < w else cv2.INTER_LINEAR
    resized = cv2.resize(image, (box.width, box.height), interpolation=interpolation)
    out = np.zeros((size, size, *image.shape[2:]), dtype=np.uint8)
    out[box.offset_y : box.offset_y + box.height, box.offset_x : box.offset_x + box.width] = resized
    return out, box


def to_source(prob: npt.NDArray[np.floating], box: Letterbox) -> npt.NDArray[np.float32]:
    """Map a ``(size, size)`` probability map back to the source resolution.

    Returns:
        ``(src_height, src_width)`` float32 (bilinear; threshold afterwards).
    """
    if prob.shape != (box.size, box.size):
        raise ValueError(f"expected a ({box.size}, {box.size}) map, got {prob.shape}")
    inner = np.ascontiguousarray(
        prob[box.offset_y : box.offset_y + box.height, box.offset_x : box.offset_x + box.width],
        dtype=np.float32,
    )
    resized = cv2.resize(inner, (box.src_width, box.src_height), interpolation=cv2.INTER_LINEAR)
    return np.asarray(resized, dtype=np.float32)
