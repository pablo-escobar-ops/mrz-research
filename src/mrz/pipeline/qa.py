"""Visual QA of end-to-end readings: block and line quads over the image, plus the texts.

Public data only (it renders MRZ text and document images). Images are BGR uint8, as in
``mrz.data.qa`` and ``mrz.colab.show``.
"""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from mrz.data.imageio import read_bgr
from mrz.data.qa import Image, tile
from mrz.data.schema import ManifestRecord
from mrz.geometry.quads import Quad, as_quad, project
from mrz.geometry.rectify import rectify
from mrz.pipeline.pipeline import MrzPipeline


def _poly(image: Image, quad: Quad, color: tuple[int, int, int]) -> None:
    cv2.polylines(image, [np.round(quad).astype(np.int32)], True, color, 2)


def reading_panel(
    pipeline: MrzPipeline, record: ManifestRecord, raw_root: Path, width: int = 900
) -> Image:
    """Rectified view around the read block: GT block (green), lines read (red), texts below.

    The view is the block rectified with generous context, so small misalignments are visible.
    Texts: ground truth, then the prediction and the candidate that produced it.
    """
    bgr = read_bgr(raw_root / record.image_path)
    reading = pipeline.read(np.ascontiguousarray(bgr[:, :, ::-1]))
    block = reading.block if reading.block is not None else as_quad(record.mrz_quad)
    view = rectify(bgr, block, 120, pad_x=0.15, pad_y=0.4)
    canvas = view.image.copy()
    _poly(canvas, project(as_quad(record.mrz_quad), view.matrix), (0, 200, 0))
    for quad in reading.line_quads:
        _poly(canvas, project(quad, view.matrix), (0, 0, 255))
    height = max(1, round(canvas.shape[0] * width / canvas.shape[1]))
    canvas = np.asarray(
        cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    texts = [f"{record.image_id}  [{reading.candidate or reading.failure}]"]
    texts += [f"GT  {t}" for t in record.texts] + [f"OUT {t}" for t in reading.lines]
    strip = np.full((18 * len(texts) + 8, width, 3), 255, np.uint8)
    for i, text in enumerate(texts):
        cv2.putText(strip, text, (6, 18 * (i + 1)), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 0, 0), 1)
    return np.vstack([canvas, strip])


def reading_grid(
    pipeline: MrzPipeline,
    records: Sequence[ManifestRecord],
    raw_root: Path,
    cols: int = 2,
    cell: int = 900,
) -> Image:
    """``reading_panel`` of several records, tiled."""
    return tile([reading_panel(pipeline, r, raw_root, cell) for r in records], cols, cell)
