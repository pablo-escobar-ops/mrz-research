"""OCR input preprocessing (NumPy/OpenCV only; mirrored by the mobile apps).

Paper, Sec. II-C: line images are resized to height 48 and fit into a fixed 48 x 1024 input.
The aspect ratio is kept and the remainder is padded on the right; lines wider than 1024 px
after the height resize are squeezed horizontally. NOT IN PAPER: the normalisation
(``x / 127.5 - 1``, as used by the OpenOCR pretrained weights) and the padding value (0 after
normalisation, i.e. mid-grey).
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

INPUT_HEIGHT = 48
INPUT_WIDTH = 1024


@dataclass(frozen=True, slots=True)
class OcrInputSpec:
    """Fixed OCR input geometry."""

    height: int = INPUT_HEIGHT
    width: int = INPUT_WIDTH


DEFAULT_SPEC = OcrInputSpec()


def resize_line(
    image_rgb: npt.NDArray[np.uint8], spec: OcrInputSpec = DEFAULT_SPEC
) -> npt.NDArray[np.uint8]:
    """Resize a line image to ``spec.height``, keeping the aspect ratio up to ``spec.width``.

    Args:
        image_rgb: ``(H, W, 3)`` uint8 RGB line image.
        spec: Target input geometry.

    Returns:
        ``(spec.height, w, 3)`` uint8 with ``w <= spec.width``.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got {image_rgb.shape}")
    h, w = image_rgb.shape[:2]
    new_w = min(spec.width, max(1, round(w * spec.height / max(1, h))))
    interpolation = cv2.INTER_AREA if h > spec.height else cv2.INTER_LINEAR
    return np.asarray(
        cv2.resize(image_rgb, (new_w, spec.height), interpolation=interpolation), np.uint8
    )


def pad_line(
    image_rgb: npt.NDArray[np.uint8], spec: OcrInputSpec = DEFAULT_SPEC
) -> tuple[npt.NDArray[np.uint8], int]:
    """Resize and right-pad one line image, still as uint8 (``to_input`` minus normalisation).

    Training batches stay uint8 until they reach the GPU (4x less data to copy than float32);
    ``mrz.ocr.data.Batch.model_input`` then applies the normalisation of ``to_input``.

    Args:
        image_rgb: ``(H, W, 3)`` uint8 RGB line image.
        spec: Target input geometry.

    Returns:
        ``(3, spec.height, spec.width)`` uint8 (padding 0) and the content width in pixels.
    """
    resized = resize_line(image_rgb, spec)
    out = np.zeros((3, spec.height, spec.width), dtype=np.uint8)
    out[:, :, : resized.shape[1]] = resized.transpose(2, 0, 1)
    return out, resized.shape[1]


def to_input(
    image_rgb: npt.NDArray[np.uint8], spec: OcrInputSpec = DEFAULT_SPEC
) -> npt.NDArray[np.float32]:
    """Resize, normalise and right-pad one line image into the model input.

    Args:
        image_rgb: ``(H, W, 3)`` uint8 RGB line image.
        spec: Target input geometry.

    Returns:
        ``(3, spec.height, spec.width)`` float32 in ``[-1, 1]``, padding = 0.
    """
    padded, width = pad_line(image_rgb, spec)
    out = padded.astype(np.float32) / 127.5 - 1.0
    out[:, :, width:] = 0.0
    return out


def to_batch(
    images_rgb: list[npt.NDArray[np.uint8]], spec: OcrInputSpec = DEFAULT_SPEC
) -> npt.NDArray[np.float32]:
    """Stack several line images into a ``(B, 3, H, W)`` float32 batch."""
    return np.stack([to_input(image, spec) for image in images_rgb])
