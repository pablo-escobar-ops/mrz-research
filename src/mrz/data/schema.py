"""Manifest schema: one validated row per image (see CLAUDE.md, data handling rules).

Coordinates are in pixels of the image referenced by ``image_path`` (relative to the raw data
root). Quads are ordered TL, TR, BR, BL in the document's frame.
"""

from typing import Literal

from pydantic import Field

from mrz.utils.config import StrictModel

Point = tuple[float, float]
QuadT = tuple[Point, Point, Point, Point]

Dataset = Literal["midv500", "midv2020", "midvlait", "private"]
Split = Literal["train", "val", "test", "unassigned"]
Sensitivity = Literal["public", "private"]
Capture = Literal["template", "scan_upright", "scan_rotated", "photo", "clip", "frame"]


class MrzLine(StrictModel):
    """One ground-truth MRZ line."""

    text: str
    quad: QuadT
    cut_off: bool = Field(description="Line is not fully inside the image.")


class RecordFlags(StrictModel):
    """Quality flags used to build task-specific views (filters never delete rows)."""

    doc_fully_visible: bool
    any_line_cut: bool
    format_ok: bool = Field(description="Line count/lengths match an ICAO layout.")
    checks_ok: bool = Field(description="All ICAO check digits valid (specimens may fail).")


class ManifestRecord(StrictModel):
    """A single image with its MRZ annotation."""

    image_id: str
    dataset: Dataset
    split: Split = "unassigned"
    sensitivity: Sensitivity = "public"
    image_path: str
    image_width: int
    image_height: int
    doc_id: str = Field(description="Physical document identity; the split key.")
    doc_type: str
    capture: Capture
    sequence: str | None = Field(default=None, description="Clip/video id for video frames.")
    frame: int | None = None
    mrz_format: str | None
    doc_quad: QuadT
    mrz_quad: QuadT = Field(description="Whole MRZ block, the detector's target region.")
    lines: tuple[MrzLine, ...]
    flags: RecordFlags

    @property
    def texts(self) -> list[str]:
        """Ground-truth MRZ lines, top to bottom."""
        return [line.text for line in self.lines]
