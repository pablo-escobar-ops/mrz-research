"""Detector sample construction and augmentation (NumPy/OpenCV).

A training sample is built with a single perspective warp from the cached image into the square
model input: letterbox (``mrz.detect.preprocess``) followed by a random rotation, zoom-out,
shift and perspective jitter. The MRZ quad goes through the same homography and is rasterised
afterwards, so the mask is exact at any augmentation strength. The target is the quad clipped to
the visible image (parts of the MRZ outside the photo or outside the canvas are background).

Photometric augmentation follows on the warped input: brightness/contrast, motion blur, JPEG
artefacts and stripe occlusion. Occluding stripes do not change the target: the detector should
still mark the whole MRZ block.

Paper, Sec. II-B lists the augmentation types (random rotation, motion blur, brightness/contrast
jitter, JPEG artefacts, random perspective, zoom-out, stripe occlusion); all magnitudes and
probabilities here are NOT IN PAPER.
"""

import cv2
import numpy as np
import numpy.typing as npt

from mrz.detect.preprocess import Letterbox, fit
from mrz.geometry.quads import Homography, Quad, as_quad, image_quad, project, rasterize
from mrz.utils.config import StrictModel

Image = npt.NDArray[np.uint8]
Range = tuple[float, float]


class DetAugConfig(StrictModel):
    """Training augmentation of detector samples (all NOT IN PAPER)."""

    p_rotate: float = 0.5
    rotation_deg: Range = (-30.0, 30.0)
    p_rot90: float = 0.15  # additionally turn by a random multiple of 90 degrees
    p_zoom_out: float = 0.5
    zoom_out: Range = (0.5, 1.0)  # scale of the image inside the canvas
    max_shift: float = 0.1  # translation, as a fraction of the input size
    p_perspective: float = 0.5
    perspective: float = 0.06  # max corner displacement, as a fraction of the input size
    p_color: float = 0.8
    brightness: Range = (-40.0, 40.0)
    contrast: Range = (0.6, 1.4)
    p_motion_blur: float = 0.3
    motion_blur_px: tuple[int, int] = (3, 13)
    p_jpeg: float = 0.3
    jpeg_quality: tuple[int, int] = (30, 90)
    p_stripes: float = 0.3
    stripes: tuple[int, int] = (1, 3)
    stripe_width: Range = (0.02, 0.06)  # fraction of the input size


def _u(rng: np.random.Generator, bounds: Range) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def random_canvas_transform(
    size: int, config: DetAugConfig, rng: np.random.Generator
) -> Homography:
    """Random ``(3, 3)`` transform of the ``size x size`` canvas onto itself."""
    c = size / 2
    angle = _u(rng, config.rotation_deg) if rng.random() < config.p_rotate else 0.0
    if rng.random() < config.p_rot90:
        angle += 90.0 * int(rng.integers(1, 4))
    zoom = _u(rng, config.zoom_out) if rng.random() < config.p_zoom_out else 1.0
    affine = np.eye(3)
    affine[:2] = cv2.getRotationMatrix2D((c, c), angle, zoom)
    shift = config.max_shift * size
    affine[:2, 2] += rng.uniform(-shift, shift, size=2)
    if rng.random() >= config.p_perspective:
        return affine
    corners = image_quad(size, size)
    jitter = rng.uniform(-config.perspective, config.perspective, size=(4, 2)) * size
    warp = cv2.getPerspectiveTransform(
        corners.astype(np.float32), (corners + jitter).astype(np.float32)
    )
    return np.asarray(warp, dtype=np.float64) @ affine


def render_sample(
    image: Image, mrz_quad: Quad, size: int, matrix: Homography | None = None
) -> tuple[Image, npt.NDArray[np.uint8]]:
    """Warp an RGB image into the model input and rasterise its MRZ target.

    Args:
        image: ``(H, W, 3)`` uint8 RGB (cached resolution).
        mrz_quad: MRZ block quad in ``image`` pixels.
        size: Side of the square model input.
        matrix: Extra canvas transform applied after the letterbox (None: plain letterbox).

    Returns:
        ``(size, size, 3)`` uint8 input and ``(size, size)`` uint8 mask with values 0/1.
    """
    h, w = image.shape[:2]
    box: Letterbox = fit(w, h, size)
    full = box.matrix() if matrix is None else matrix @ box.matrix()
    warped = cv2.warpPerspective(
        image, full, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    target = rasterize([project(as_quad(mrz_quad), full)], size, size)
    # Pixel centres 0 .. w-1: fillPoly includes the boundary, so (w, h) would add a row/column.
    visible = rasterize([project(image_quad(w - 1, h - 1), full)], size, size)
    mask = ((target > 0) & (visible > 0)).astype(np.uint8)
    return np.asarray(warped, dtype=np.uint8), mask


def _motion_blur(image: Image, length: int, angle: float) -> Image:
    line = np.zeros((length, length), np.float32)
    line[length // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    kernel = np.asarray(cv2.warpAffine(line, rotation, (length, length)), np.float32)
    kernel /= max(float(kernel.sum()), 1e-6)
    return np.asarray(cv2.filter2D(image, -1, kernel), np.uint8)


def _stripes(image: Image, config: DetAugConfig, rng: np.random.Generator) -> Image:
    out = image.copy()
    size = image.shape[0]
    for _ in range(int(rng.integers(config.stripes[0], config.stripes[1] + 1))):
        angle = float(rng.uniform(0, np.pi))
        cx, cy = rng.uniform(0, size, size=2)
        dx, dy = np.cos(angle) * 2 * size, np.sin(angle) * 2 * size
        thickness = max(1, round(_u(rng, config.stripe_width) * size))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        p0 = (round(cx - dx), round(cy - dy))
        p1 = (round(cx + dx), round(cy + dy))
        cv2.line(out, p0, p1, color, thickness)
    return out


def photometric(image: Image, config: DetAugConfig, rng: np.random.Generator) -> Image:
    """Brightness/contrast, motion blur, JPEG and stripe occlusion on an RGB input."""
    out = image
    if rng.random() < config.p_color:
        work = out.astype(np.float32)
        work = (work - 127.5) * _u(rng, config.contrast) + 127.5 + _u(rng, config.brightness)
        out = np.clip(work, 0, 255).astype(np.uint8)
    if rng.random() < config.p_motion_blur:
        length = int(rng.integers(config.motion_blur_px[0], config.motion_blur_px[1] + 1))
        out = _motion_blur(out, length, float(rng.uniform(0, 180)))
    if rng.random() < config.p_stripes:
        out = _stripes(out, config, rng)
    if rng.random() < config.p_jpeg:
        quality = int(rng.integers(config.jpeg_quality[0], config.jpeg_quality[1] + 1))
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = np.asarray(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), np.uint8)
    return np.ascontiguousarray(out)


def augment_sample(
    image: Image, mrz_quad: Quad, size: int, config: DetAugConfig, rng: np.random.Generator
) -> tuple[Image, npt.NDArray[np.uint8]]:
    """Random geometric + photometric training sample (see ``render_sample`` for the outputs)."""
    warped, mask = render_sample(image, mrz_quad, size, random_canvas_transform(size, config, rng))
    return photometric(warped, config, rng), mask
