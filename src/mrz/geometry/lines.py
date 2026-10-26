"""MRZ line splitting (paper, Sec. II-D, stage iii).

The block quad is rectified to a small analysis image in which every line is
``analysis_line_height`` pixels apart. The number of lines follows from the block's aspect ratio
(``>= 7.5``: 2 lines, TD2/TD3; otherwise 3, TD1), and the block is split into equidistant
bands. Each band is then refined vertically: the block is binarised (Otsu, dark text), the row
profile of ink around the band locates the text rows, and a connected-component check confirms
that they hold characters. A band that fails the check keeps its equidistant position.

Line boxes are mapped back to the source image as quads (TL, TR, BR, BL), so OCR crops are
rectified once, directly from the full-resolution image, exactly like the ground-truth line
crops the recognizer was trained and evaluated on (``mrz.geometry.rectify``).

NOT IN PAPER: the analysis resolution, the search window around each band, the profile
threshold, the character-count check and the height of a band that fails refinement.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from mrz.geometry.quads import Quad, as_quad, project
from mrz.geometry.rectify import quad_size, rectify

DEFAULT_ASPECT_THRESHOLD = 7.5  # paper: w / h >= 7.5 -> 2 lines


@dataclass(frozen=True, slots=True)
class SplitParams:
    """Line-splitting parameters (all NOT IN PAPER except ``aspect_threshold``)."""

    aspect_threshold: float = DEFAULT_ASPECT_THRESHOLD
    analysis_line_height: int = 32  # analysis pixels per line pitch
    search_pad: float = 0.25  # context rectified above/below the block, in line pitches
    window: float = 0.75  # half height of a band's search window, in line pitches
    profile_threshold: float = 0.35  # ink rows: profile >= this x the window maximum
    min_text_height: float = 0.3  # text run height bounds, in line pitches
    max_text_height: float = 1.1
    min_chars: int = 8  # character-sized components a refined line must contain
    fallback_height: float = 0.65  # height of an unrefined band, in line pitches
    # Refined boxes hug the ink (cap height); ground-truth line quads, around which the OCR crop
    # window was trained, are ~15% taller (median on MIDV-LAIT with oracle masks: 0.865).
    height_scale: float = 1.15


DEFAULT_SPLIT = SplitParams()


@dataclass(frozen=True, slots=True)
class LineSplit:
    """Lines found in one block.

    Attributes:
        quads: One source-image quad per line, top to bottom.
        refined: Whether each line passed the ink/connected-component refinement.
        aspect: Width / height of the block quad.
    """

    quads: tuple[Quad, ...]
    refined: tuple[bool, ...]
    aspect: float

    @property
    def n_lines(self) -> int:
        """Number of lines."""
        return len(self.quads)


def lines_for_aspect(aspect: float, threshold: float = DEFAULT_ASPECT_THRESHOLD) -> int:
    """Number of MRZ lines implied by a block's aspect ratio (2 for TD2/TD3, 3 for TD1)."""
    return 2 if aspect >= threshold else 3


def _ink(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return np.asarray(binary > 0, dtype=np.bool_)


def _runs(rows: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``[start, end)`` index ranges of consecutive True values."""
    padded = np.concatenate([[False], rows, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _count_chars(ink: npt.NDArray[np.bool_], height: int) -> int:
    """Connected components at least half as tall as the text (characters, not noise)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    return int(np.sum(stats[1:, cv2.CC_STAT_HEIGHT] >= 0.5 * height)) if n > 1 else 0


def _refine(
    profile: npt.NDArray[np.float64],
    ink: npt.NDArray[np.bool_],
    centre: float,
    pitch: float,
    params: SplitParams,
) -> tuple[int, int] | None:
    """Text rows ``[y0, y1)`` of the line expected around ``centre``, or None."""
    lo = max(0, int(centre - params.window * pitch))
    hi = min(len(profile), int(np.ceil(centre + params.window * pitch)))
    window = profile[lo:hi]
    if window.size == 0:
        return None
    peak = float(np.max(window))
    if peak <= 0:
        return None
    runs = _runs(window >= params.profile_threshold * peak)
    if not runs:
        return None
    # The run with the most ink, discounted by its distance to the expected centre.
    best = max(
        runs,
        key=lambda r: (
            window[r[0] : r[1]].sum() / (1.0 + abs(lo + (r[0] + r[1]) / 2 - centre) / pitch)
        ),
    )
    y0, y1 = lo + best[0], lo + best[1]
    height = y1 - y0
    if not params.min_text_height * pitch <= height <= params.max_text_height * pitch:
        return None
    if _count_chars(ink[y0:y1], height) < params.min_chars:
        return None
    return y0, y1


def split_lines(
    image: npt.NDArray[np.uint8],
    block: Quad,
    params: SplitParams = DEFAULT_SPLIT,
    n_lines: int | None = None,
) -> LineSplit:
    """Split an MRZ block into line quads in source-image coordinates.

    Args:
        image: Source image, ``(H, W, 3)`` RGB or ``(H, W)`` gray uint8.
        block: Block quad (TL, TR, BR, BL) in source pixels.
        params: Splitting parameters.
        n_lines: Number of lines to split into; ``None`` applies the aspect rule (paper).

    Raises:
        ValueError: for a degenerate block quad or a non-positive ``n_lines``.
    """
    q = as_quad(block)
    width, height = quad_size(q)
    if width < 1.0 or height < 1.0:
        raise ValueError(f"degenerate block of size {width:.1f} x {height:.1f}")
    if n_lines is not None and n_lines < 1:
        raise ValueError(f"n_lines must be positive, got {n_lines}")
    aspect = width / height
    n = n_lines if n_lines is not None else lines_for_aspect(aspect, params.aspect_threshold)
    pitch = float(params.analysis_line_height)
    block_height = round(n * pitch)
    analysis = rectify(image, q, block_height, pad_y=params.search_pad * pitch / block_height)
    x0, top, x1, _ = analysis.inner_box
    ink = _ink(analysis.image)
    profile = np.convolve(ink.mean(axis=1), np.array([0.25, 0.5, 0.25]), mode="same")

    boxes: list[tuple[float, float]] = []
    refined: list[bool] = []
    for i in range(n):
        centre = top + (i + 0.5) * pitch
        rows = _refine(profile, ink, centre, pitch, params)
        if rows is not None and boxes and rows[0] < boxes[-1][1]:
            rows = None  # overlaps the previous line: the profile could not separate them
        if rows is None:
            half = params.fallback_height * pitch / 2
            boxes.append((centre - half, centre + half))
        else:
            mid, half = (rows[0] + rows[1]) / 2, params.height_scale * (rows[1] - rows[0]) / 2
            boxes.append((mid - half, mid + half))
        refined.append(rows is not None)

    back = np.asarray(np.linalg.inv(analysis.matrix), dtype=np.float64)
    quads = tuple(
        as_quad(project(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), back))
        for y0, y1 in boxes
    )
    return LineSplit(quads, tuple(refined), aspect)
