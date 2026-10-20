"""Crop-window sampling and photometric augmentation for cached real line crops (NumPy/OpenCV).

Real crops come from ``mrz.ocr.crops`` with stored context around the tight line box. Training
samples an imprecise window around that box, as the line splitter will produce at inference
(paper: augmentations during OCR training are NOT IN PAPER), plus light photometric noise on
top of the capture noise already in MIDV. Evaluation uses one fixed, centred window.
"""

import cv2
import numpy as np
import numpy.typing as npt

from mrz.utils.config import StrictModel

Image = npt.NDArray[np.uint8]
Box = tuple[float, float, float, float]
Range = tuple[float, float]


class WindowConfig(StrictModel):
    """Crop window around the tight line box, in units of the line height."""

    margin_x: Range = (0.3, 0.3)  # left and right margins (sampled independently)
    margin_y: Range = (0.15, 0.15)  # top and bottom margins (negative values cut into glyphs)


class CropAugConfig(StrictModel):
    """Training augmentation of real line crops (all NOT IN PAPER)."""

    window: WindowConfig = WindowConfig(margin_x=(0.0, 0.8), margin_y=(-0.06, 0.5))
    rotation_deg: Range = (-1.5, 1.5)
    p_gaussian_blur: float = 0.2
    blur_sigma: Range = (0.3, 1.2)
    brightness: Range = (-30.0, 30.0)
    contrast: Range = (0.7, 1.3)
    p_grayscale: float = 0.2
    p_downscale: float = 0.3
    downscale: Range = (0.45, 0.9)
    p_jpeg: float = 0.3
    jpeg_quality: tuple[int, int] = (30, 90)


def _u(rng: np.random.Generator, bounds: Range) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def crop_window(
    image: Image, inner_box: Box, window: WindowConfig, rng: np.random.Generator | None = None
) -> Image:
    """Cut a window around ``inner_box`` with margins drawn from ``window`` (fixed if no rng).

    With ``rng=None`` the lower bound of each margin range is used.
    """
    x0, y0, x1, y1 = inner_box
    height = y1 - y0

    def margin(bounds: Range) -> float:
        return (bounds[0] if rng is None else _u(rng, bounds)) * height

    left, right = x0 - margin(window.margin_x), x1 + margin(window.margin_x)
    top, bottom = y0 - margin(window.margin_y), y1 + margin(window.margin_y)
    h, w = image.shape[:2]
    xa, xb = max(0, round(left)), min(w, round(right))
    ya, yb = max(0, round(top)), min(h, round(bottom))
    if xb - xa < 2 or yb - ya < 2:
        return image
    return image[ya:yb, xa:xb]


def augment_crop(
    image: Image, inner_box: Box, config: CropAugConfig, rng: np.random.Generator
) -> Image:
    """Random window + geometric/photometric augmentation of one cached RGB crop."""
    angle = _u(rng, config.rotation_deg)
    if angle:
        h, w = image.shape[:2]
        cx, cy = (inner_box[0] + inner_box[2]) / 2, (inner_box[1] + inner_box[3]) / 2
        matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        image = np.asarray(
            cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE), np.uint8
        )
    out = crop_window(image, inner_box, config.window, rng)

    work = out.astype(np.float32)
    work = (work - 127.5) * _u(rng, config.contrast) + 127.5 + _u(rng, config.brightness)
    if rng.random() < config.p_grayscale:
        work[...] = work.mean(axis=2, keepdims=True)
    if rng.random() < config.p_gaussian_blur:
        work = np.asarray(cv2.GaussianBlur(work, (0, 0), _u(rng, config.blur_sigma)), np.float32)
    out = np.clip(work, 0, 255).astype(np.uint8)

    if rng.random() < config.p_downscale:
        h, w = out.shape[:2]
        factor = _u(rng, config.downscale)
        small = cv2.resize(
            out, (max(8, int(w * factor)), max(4, int(h * factor))), interpolation=cv2.INTER_AREA
        )
        out = np.asarray(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), np.uint8)
    if rng.random() < config.p_jpeg:
        quality = int(rng.integers(config.jpeg_quality[0], config.jpeg_quality[1] + 1))
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = np.asarray(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), np.uint8)
    return np.ascontiguousarray(out)
