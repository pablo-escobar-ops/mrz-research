"""MRZ layouts defined by ICAO 9303 (Parts 4-7)."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from mrz.core.errors import MrzFormatError


@dataclass(frozen=True, slots=True)
class LayoutSpec:
    """Geometry of an MRZ layout."""

    n_lines: int
    line_length: int


class MrzFormat(Enum):
    """Supported MRZ layouts.

    TD1: ID cards (3 x 30), TD2: ID cards / older docs (2 x 36), TD3: passports (2 x 44),
    MRV-A / MRV-B: visas (2 x 44 / 2 x 36, document code starting with ``V``, no composite
    check digit).
    """

    # String values, not LayoutSpec: Enum members with equal values become aliases, and
    # TD3/MRV-A (and TD2/MRV-B) share the same geometry.
    TD1 = "TD1"
    TD2 = "TD2"
    TD3 = "TD3"
    MRVA = "MRVA"
    MRVB = "MRVB"

    @property
    def spec(self) -> LayoutSpec:
        """Line count and line length of this layout."""
        return _SPECS[self]

    @property
    def n_lines(self) -> int:
        """Number of MRZ lines."""
        return self.spec.n_lines

    @property
    def line_length(self) -> int:
        """Number of characters per line."""
        return self.spec.line_length

    @property
    def is_visa(self) -> bool:
        """True for machine-readable visa layouts."""
        return self in (MrzFormat.MRVA, MrzFormat.MRVB)


_SPECS: dict[MrzFormat, LayoutSpec] = {
    MrzFormat.TD1: LayoutSpec(3, 30),
    MrzFormat.TD2: LayoutSpec(2, 36),
    MrzFormat.TD3: LayoutSpec(2, 44),
    MrzFormat.MRVA: LayoutSpec(2, 44),
    MrzFormat.MRVB: LayoutSpec(2, 36),
}

MAX_LINE_LENGTH = max(f.line_length for f in MrzFormat)


def infer_format(lines: Sequence[str]) -> MrzFormat:
    """Infer the MRZ layout from line count, line lengths and (for 2-line MRZs) document code.

    Raises:
        MrzFormatError: if the lines don't match any layout.
    """
    lengths = {len(line) for line in lines}
    if len(lengths) != 1:
        raise MrzFormatError(f"inconsistent line lengths: {sorted(len(x) for x in lines)}")
    shape = (len(lines), lengths.pop())
    is_visa = len(lines) == 2 and lines[0].startswith("V")
    match shape:
        case (3, 30):
            return MrzFormat.TD1
        case (2, 36):
            return MrzFormat.MRVB if is_visa else MrzFormat.TD2
        case (2, 44):
            return MrzFormat.MRVA if is_visa else MrzFormat.TD3
    raise MrzFormatError(f"no MRZ layout with {shape[0]} lines of {shape[1]} characters")
