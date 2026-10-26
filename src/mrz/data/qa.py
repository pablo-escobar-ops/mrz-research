"""Visual QA of manifests: overlay annotations on images and tile them into a grid.

Colors (BGR): document quad blue, MRZ block green, MRZ lines red (cut-off lines yellow); the
document quad's first point (top-left in document frame) is marked with a filled circle so that
quad ordering errors are visible at a glance.
"""

import random
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from mrz.data.imageio import read_bgr
from mrz.data.schema import ManifestRecord

Image = npt.NDArray[np.uint8]

_BLUE, _GREEN, _RED, _YELLOW = (255, 0, 0), (0, 200, 0), (0, 0, 255), (0, 220, 255)


def draw_record(record: ManifestRecord, raw_root: Path, max_side: int = 1024) -> Image:
    """The record's image, downscaled to ``max_side``, with its annotations drawn on top."""
    image = read_bgr(raw_root / record.image_path)
    factor = min(1.0, max_side / max(image.shape[:2]))
    if factor < 1.0:
        image = np.asarray(
            cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA), np.uint8
        )
    thickness = max(2, round(max(image.shape[:2]) / 400))

    def pts(quad: Sequence[Sequence[float]]) -> npt.NDArray[np.int32]:
        return np.asarray(np.round(np.asarray(quad) * factor), dtype=np.int32)

    cv2.polylines(image, [pts(record.doc_quad)], True, _BLUE, thickness)
    cv2.circle(image, tuple(int(v) for v in pts(record.doc_quad)[0]), 3 * thickness, _BLUE, -1)
    cv2.polylines(image, [pts(record.mrz_quad)], True, _GREEN, thickness)
    for line in record.lines:
        cv2.polylines(image, [pts(line.quad)], True, _YELLOW if line.cut_off else _RED, thickness)
    return image


def tile(images: Sequence[Image], cols: int = 4, cell: int = 360) -> Image:
    """Letterbox each image into a ``cell x cell`` square and tile them row-major."""
    rows = -(-len(images) // cols)
    grid = np.full((rows * cell, cols * cell, 3), 32, dtype=np.uint8)
    for i, image in enumerate(images):
        factor = cell / max(image.shape[:2])
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y = r * cell + (cell - small.shape[0]) // 2
        x = c * cell + (cell - small.shape[1]) // 2
        grid[y : y + small.shape[0], x : x + small.shape[1]] = small
    return grid


def qa_grid(
    records: Sequence[ManifestRecord], raw_root: Path, n: int = 16, seed: int = 0, cols: int = 4
) -> Image:
    """Tile ``n`` randomly sampled records with their annotations drawn."""
    sample = random.Random(seed).sample(list(records), min(n, len(records)))
    return tile([draw_record(r, raw_root) for r in sample], cols=cols)


def mrz_crops(record: ManifestRecord, raw_root: Path, height: int = 48) -> list[Image]:
    """Rectified crops of each ground-truth line (quick check that the text matches)."""
    image = read_bgr(raw_root / record.image_path)
    crops = []
    for line in record.lines:
        quad = np.asarray(line.quad, dtype=np.float32)
        width = round(
            height
            * np.linalg.norm(quad[1] - quad[0])
            / max(1.0, float(np.linalg.norm(quad[3] - quad[0])))
        )
        dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(quad, dst)
        crops.append(
            np.asarray(cv2.warpPerspective(image, matrix, (width, height)), dtype=np.uint8)
        )
    return crops
