"""Render an MRZ line in OCR-B and degrade it like a camera capture (Syn-MRZ image side).

Paper, Sec. II-D: isolated TD1/TD2/TD3 lines in OCR-B with character jitter, spacing
variation, blur, bleed, rescaling and JPEG compression. Magnitudes and probabilities are NOT IN
PAPER; they live in ``RenderParams`` (configs/synth/*.yaml).

The renderer is deterministic given its ``numpy.random.Generator``.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from mrz.utils.config import StrictModel

RGB = npt.NDArray[np.uint8]
Range = tuple[float, float]


class RenderParams(StrictModel):
    """Sampling ranges (uniform) and probabilities for one rendered line."""

    font_size: tuple[int, int] = (28, 56)
    char_spacing: Range = (-0.04, 0.12)  # extra advance, fraction of the glyph advance
    char_jitter_x: Range = (0.0, 0.04)  # max per-glyph offset, fraction of font size
    char_jitter_y: Range = (0.0, 0.05)
    baseline_wave: Range = (0.0, 0.03)  # sinusoidal baseline drift, fraction of font size
    p_bleed: float = 0.35
    p_thin: float = 0.2
    ink_value: Range = (0.0, 90.0)  # 0 = black ink
    paper_value: Range = (150.0, 255.0)
    p_color_cast: float = 0.6
    color_cast: float = 25.0  # max per-channel offset of the paper/ink colour
    p_gradient: float = 0.5
    gradient_strength: Range = (0.0, 60.0)
    texture_noise: Range = (0.0, 18.0)
    rotation_deg: Range = (-1.5, 1.5)
    shear: Range = (-0.08, 0.08)
    margin_y: Range = (-0.08, 0.55)  # top/bottom crop margin, fraction of text height
    margin_x: Range = (0.0, 0.6)  # left/right crop margin, fraction of glyph advance
    p_gaussian_blur: float = 0.5
    blur_sigma: Range = (0.3, 1.8)
    p_motion_blur: float = 0.25
    motion_blur_len: tuple[int, int] = (3, 9)
    p_downscale: float = 0.6
    downscale: Range = (0.3, 0.9)
    sensor_noise: Range = (0.0, 8.0)
    p_jpeg: float = 0.7
    jpeg_quality: tuple[int, int] = (25, 95)


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _uniform(rng: np.random.Generator, bounds: Range) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def render_glyph_mask(
    text: str, font_path: Path, params: RenderParams, rng: np.random.Generator
) -> npt.NDArray[np.uint8]:
    """Ink coverage mask (0..255) of ``text`` with per-glyph jitter on a padded canvas."""
    size = int(rng.integers(params.font_size[0], params.font_size[1] + 1))
    font = _font(str(font_path), size)
    advance = font.getlength("0") * (1.0 + _uniform(rng, params.char_spacing))
    jitter_x = _uniform(rng, params.char_jitter_x) * size
    jitter_y = _uniform(rng, params.char_jitter_y) * size
    wave_amp = _uniform(rng, params.baseline_wave) * size
    wave_phase, wave_freq = rng.uniform(0, 2 * np.pi), rng.uniform(0.02, 0.15)

    pad = size  # enough for the +-1.5 deg rotation applied later
    width = int(advance * len(text) + 2 * pad)
    height = int(size * 1.6 + 2 * pad)
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    baseline = pad + size
    for i, ch in enumerate(text):
        x = pad + i * advance + rng.uniform(-jitter_x, jitter_x)
        y = (
            baseline
            + rng.uniform(-jitter_y, jitter_y)
            + wave_amp * np.sin(wave_phase + wave_freq * i)
        )
        draw.text((x, y), ch, font=font, fill=255, anchor="ls")
    mask = np.asarray(canvas, dtype=np.uint8)

    kernel = np.ones((2, 2), np.uint8)
    if rng.random() < params.p_bleed:
        mask = np.asarray(cv2.dilate(mask, kernel, iterations=int(rng.integers(1, 3))), np.uint8)
    elif rng.random() < params.p_thin and size > 36:
        mask = np.asarray(cv2.erode(mask, kernel, iterations=1), np.uint8)
    return np.asarray(mask, dtype=np.uint8)


def _background(
    height: int, width: int, params: RenderParams, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Grayscale paper: base value + optional linear gradient + low-frequency texture."""
    bg = np.full((height, width), _uniform(rng, params.paper_value), dtype=np.float32)
    if rng.random() < params.p_gradient:
        strength = _uniform(rng, params.gradient_strength)
        angle = rng.uniform(0, 2 * np.pi)
        xs = np.linspace(-0.5, 0.5, width, dtype=np.float32) * np.float32(np.cos(angle) * strength)
        ys = np.linspace(-0.5, 0.5, height, dtype=np.float32) * np.float32(np.sin(angle) * strength)
        bg += ys[:, None] + xs[None, :]
    sigma = _uniform(rng, params.texture_noise)
    if sigma > 0:
        coarse = rng.standard_normal((max(1, height // 4), max(1, width // 4)), dtype=np.float32)
        bg += np.asarray(cv2.resize(coarse * sigma, (width, height)), np.float32)
    return bg


def _tight_crop(
    mask: npt.NDArray[np.uint8], params: RenderParams, rng: np.random.Generator
) -> tuple[int, int, int, int]:
    """Text bounding box plus random margins (negative vertical margins cut into glyphs)."""
    x, y, w, h = cv2.boundingRect(np.asarray(mask > 64, np.uint8))
    glyph_w = 0.7 * h  # OCR-B advance is ~0.7x the cap height
    top = int(_uniform(rng, params.margin_y) * h)
    bottom = int(_uniform(rng, params.margin_y) * h)
    left = int(_uniform(rng, params.margin_x) * glyph_w)
    right = int(_uniform(rng, params.margin_x) * glyph_w)
    height, width = mask.shape
    return max(0, y - top), min(height, y + h + bottom), max(0, x - left), min(width, x + w + right)


def _motion_kernel(length: int, angle: float) -> npt.NDArray[np.float32]:
    kernel: npt.NDArray[np.float32] = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = np.asarray(cv2.warpAffine(kernel, rot, (length, length)), np.float32)
    return np.asarray(kernel / max(kernel.sum(), 1e-6), dtype=np.float32)


def _colorize(gray: npt.NDArray[np.float32], params: RenderParams, rng: np.random.Generator) -> RGB:
    """Per-channel affine colour cast of a grayscale rendering (tints paper and ink alike).

    Applied as a 256-entry lookup table on the uint8 image: about 10x cheaper than float math
    over every pixel, which matters on Colab's 2 vCPUs.
    """
    rgb = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if rng.random() >= params.p_color_cast:
        return np.asarray(rgb, np.uint8)
    gain = rng.uniform(0.85, 1.0, size=3).astype(np.float32)
    offset = rng.uniform(-params.color_cast, params.color_cast, size=3).astype(np.float32)
    levels = np.arange(256, dtype=np.float32)[:, None]
    lut = np.clip(levels * gain + offset, 0, 255).astype(np.uint8).reshape(256, 1, 3)
    return np.asarray(cv2.LUT(rgb, lut), np.uint8)


def render_line(text: str, font_path: Path, params: RenderParams, rng: np.random.Generator) -> RGB:
    """Render ``text`` as a degraded RGB line image (variable size, text roughly centred)."""
    mask = render_glyph_mask(text, font_path, params, rng)
    height, width = mask.shape

    # Small rotation + shear on the coverage mask (sharp), before compositing.
    angle = _uniform(rng, params.rotation_deg)
    shear = _uniform(rng, params.shear)
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    affine[0, 1] += shear
    affine[0, 2] -= shear * height / 2
    mask = np.asarray(cv2.warpAffine(mask, affine, (width, height)), np.uint8)

    # Grayscale compositing: paper + ink, blur, sensor noise. Colour is applied once at the end.
    y0, y1, x0, x1 = _tight_crop(mask, params, rng)
    alpha = mask[y0:y1, x0:x1].astype(np.float32) * np.float32(1 / 255)
    image = _background(y1 - y0, x1 - x0, params, rng)
    image += (np.float32(_uniform(rng, params.ink_value)) - image) * alpha
    if rng.random() < params.p_gaussian_blur:
        image = np.asarray(cv2.GaussianBlur(image, (0, 0), _uniform(rng, params.blur_sigma)))
    if rng.random() < params.p_motion_blur:
        length = int(rng.integers(params.motion_blur_len[0], params.motion_blur_len[1] + 1))
        image = np.asarray(cv2.filter2D(image, -1, _motion_kernel(length, rng.uniform(0, 180))))
    noise = _uniform(rng, params.sensor_noise)
    if noise > 0:
        image += rng.standard_normal(image.shape, dtype=np.float32) * np.float32(noise)
    result = _colorize(image, params, rng)

    if rng.random() < params.p_downscale:
        factor = _uniform(rng, params.downscale)
        h, w = result.shape[:2]
        size = (max(8, int(w * factor)), max(4, int(h * factor)))
        small = cv2.resize(result, size, interpolation=cv2.INTER_AREA)
        result = np.asarray(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), np.uint8)
    if rng.random() < params.p_jpeg:
        quality = int(rng.integers(params.jpeg_quality[0], params.jpeg_quality[1] + 1))
        ok, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            result = np.asarray(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), np.uint8)
    return result
