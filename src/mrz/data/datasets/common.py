"""Helpers shared by the dataset modules."""

import re
from collections.abc import Iterable

from mrz.data.records import TemplateMrz
from mrz.geometry.quads import Quad

_MRZ_LINE = re.compile(r"^[0-9A-Z<]{25,50}$")


def looks_like_mrz_line(text: str) -> bool:
    """Heuristic for unlabeled fields (MIDV-500): MRZ alphabet, a filler, plausible length."""
    return bool(_MRZ_LINE.match(text)) and "<" in text


def template_from_lines(
    width: float, height: float, lines: Iterable[tuple[str, Quad]]
) -> TemplateMrz:
    """Build a ``TemplateMrz`` with lines ordered top to bottom by their vertical center."""
    ordered = sorted(lines, key=lambda item: float(item[1][:, 1].mean()))
    return TemplateMrz(
        width=width,
        height=height,
        texts=tuple(text for text, _ in ordered),
        quads=tuple(quad for _, quad in ordered),
    )
