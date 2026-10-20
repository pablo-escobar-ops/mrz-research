"""Build manifest records from template-space MRZ annotations.

All three MIDV datasets annotate MRZ lines once per document *template* and give, per captured
image, only the document quadrilateral. The template-to-image homography maps the template's
line rectangles into the image.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mrz.core import MrzError, parse_mrz
from mrz.data.schema import (
    Capture,
    Dataset,
    ManifestRecord,
    MrzLine,
    QuadT,
    RecordFlags,
)
from mrz.geometry.quads import (
    Quad,
    as_quad,
    homography,
    image_quad,
    is_inside,
    line_block,
    project,
    rect_to_quad_ccw,
)
from mrz.geometry.rectify import quad_size

# Padding of the MRZ block above/below its lines, as a fraction of the mean line height.
# NOT IN PAPER: the paper does not define the extent of the segmentation target.
DEFAULT_BLOCK_PAD_RATIO = 0.35


@dataclass(frozen=True, slots=True)
class TemplateMrz:
    """MRZ lines of one document in template (ideal, rectified) coordinates.

    Attributes:
        width: Template image width.
        height: Template image height.
        texts: MRZ lines, top to bottom.
        quads: Line quads in template pixels, in reading order.
        rotated_ccw: The template image shows the document rotated 90 degrees
            counter-clockwise (portrait scan of a landscape page). Per-image document quads are
            in the document's natural orientation, so the template corners are re-ordered.
    """

    width: float
    height: float
    texts: tuple[str, ...]
    quads: tuple[Quad, ...]
    rotated_ccw: bool = False

    def __post_init__(self) -> None:
        if len(self.texts) != len(self.quads) or not self.texts:
            raise ValueError("a template needs at least one line and one quad per line")

    def corners(self) -> Quad:
        """Template image corners ordered TL, TR, BR, BL in the document's natural frame."""
        if self.rotated_ccw:
            return rect_to_quad_ccw(0.0, 0.0, self.width, self.height)
        return image_quad(self.width, self.height)


def _to_tuple(quad: Quad) -> QuadT:
    q = [(round(float(x), 2), round(float(y), 2)) for x, y in quad]
    return (q[0], q[1], q[2], q[3])


def _text_flags(texts: Sequence[str]) -> tuple[str | None, bool, bool]:
    try:
        record = parse_mrz(texts)
    except MrzError:
        return None, False, False
    return record.format.value, True, record.is_valid


def build_record(
    *,
    template: TemplateMrz,
    doc_quad: Quad | Sequence[Sequence[float]],
    image_id: str,
    dataset: Dataset,
    image_path: str,
    image_width: int,
    image_height: int,
    doc_id: str,
    doc_type: str,
    capture: Capture,
    sequence: str | None = None,
    frame: int | None = None,
    block_pad_ratio: float = DEFAULT_BLOCK_PAD_RATIO,
) -> ManifestRecord:
    """Project a template MRZ annotation into an image and assemble its manifest row."""
    doc = as_quad(doc_quad)
    matrix = homography(template.corners(), doc)

    line_heights = [quad_size(q)[1] for q in template.quads]
    block_tpl = line_block(template.quads, pad=block_pad_ratio * float(np.mean(line_heights)))

    lines = []
    for text, quad in zip(template.texts, template.quads, strict=True):
        projected = project(quad, matrix)
        lines.append(
            MrzLine(
                text=text,
                quad=_to_tuple(projected),
                cut_off=not is_inside(projected, image_width, image_height),
            )
        )
    mrz_format, format_ok, checks_ok = _text_flags(template.texts)
    return ManifestRecord(
        image_id=image_id,
        dataset=dataset,
        image_path=image_path,
        image_width=image_width,
        image_height=image_height,
        doc_id=doc_id,
        doc_type=doc_type,
        capture=capture,
        sequence=sequence,
        frame=frame,
        mrz_format=mrz_format,
        doc_quad=_to_tuple(doc),
        mrz_quad=_to_tuple(project(block_tpl, matrix)),
        lines=tuple(lines),
        flags=RecordFlags(
            doc_fully_visible=is_inside(doc, image_width, image_height),
            any_line_cut=any(line.cut_off for line in lines),
            format_ok=format_ok,
            checks_ok=checks_ok,
        ),
    )
