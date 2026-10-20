"""Field-level parsing and check-digit validation of MRZ text.

Parsing is *lenient*: fields are always extracted, and check-digit outcomes are reported in
``MrzRecord.checks`` rather than raised. This lets the pipeline compare candidate readings by
their number of valid checks (paper, Sec. II-C).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mrz.core.alphabet import FILLER
from mrz.core.checksum import is_valid_check_digit
from mrz.core.formats import MrzFormat, infer_format


@dataclass(frozen=True, slots=True)
class MrzRecord:
    """Parsed MRZ. Text fields keep their raw MRZ form except names (fillers -> spaces)."""

    format: MrzFormat
    document_code: str
    issuing_state: str
    document_number: str
    nationality: str
    birth_date: str  # YYMMDD
    sex: str
    expiry_date: str  # YYMMDD
    surname: str
    given_names: str
    optional_data_1: str
    optional_data_2: str
    checks: Mapping[str, bool] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """True if every check digit present in the layout is valid."""
        return all(self.checks.values())

    @property
    def n_valid_checks(self) -> int:
        """Number of valid check digits."""
        return sum(self.checks.values())


def parse_mrz(lines: Sequence[str]) -> MrzRecord:
    """Parse MRZ lines into an ``MrzRecord``.

    Args:
        lines: The MRZ lines, top to bottom, without trailing whitespace.

    Raises:
        MrzFormatError: if the lines don't match a known layout.
    """
    fmt = infer_format(lines)
    if fmt is MrzFormat.TD1:
        return _parse_td1(lines)
    return _parse_two_line(lines, fmt)


def _strip_fillers(value: str) -> str:
    return value.rstrip(FILLER)


def _split_names(field_text: str) -> tuple[str, str]:
    surname, _, given = field_text.partition(FILLER * 2)
    return _clean_name(surname), _clean_name(given)


def _clean_name(value: str) -> str:
    return " ".join(part for part in value.split(FILLER) if part)


def _parse_two_line(lines: Sequence[str], fmt: MrzFormat) -> MrzRecord:
    """TD2, TD3, MRV-A and MRV-B share the same line-2 layout up to position 28."""
    l1, l2 = lines
    width = fmt.line_length
    surname, given = _split_names(l1[5:])

    checks = {
        "document_number": is_valid_check_digit(l2[0:9], l2[9]),
        "birth_date": is_valid_check_digit(l2[13:19], l2[19]),
        "expiry_date": is_valid_check_digit(l2[21:27], l2[27]),
    }
    if fmt is MrzFormat.TD3:
        optional = l2[28:42]
        checks["personal_number"] = is_valid_check_digit(optional, l2[42])
    else:
        optional = l2[28:width] if fmt.is_visa else l2[28 : width - 1]
    if not fmt.is_visa:
        composite = l2[0:10] + l2[13:20] + l2[21 : width - 1]
        checks["composite"] = is_valid_check_digit(composite, l2[width - 1])

    return MrzRecord(
        format=fmt,
        document_code=_strip_fillers(l1[0:2]),
        issuing_state=_strip_fillers(l1[2:5]),
        document_number=_strip_fillers(l2[0:9]),
        nationality=_strip_fillers(l2[10:13]),
        birth_date=l2[13:19],
        sex=l2[20],
        expiry_date=l2[21:27],
        surname=surname,
        given_names=given,
        optional_data_1=_strip_fillers(optional),
        optional_data_2="",
        checks=checks,
    )


def _parse_td1(lines: Sequence[str]) -> MrzRecord:
    l1, l2, l3 = lines
    surname, given = _split_names(l3)

    number, number_check, optional_1 = l1[5:14], l1[14], l1[15:30]
    if number_check == FILLER and _strip_fillers(optional_1):
        # Long document number (ICAO 9303-5, note j): the number continues in the optional
        # field up to the first filler, and the last character before it is the check digit.
        extension = optional_1.split(FILLER, 1)[0]
        number, number_check = number + extension[:-1], extension[-1:]
        optional_1 = optional_1[len(extension) :]

    checks = {
        "document_number": is_valid_check_digit(number, number_check),
        "birth_date": is_valid_check_digit(l2[0:6], l2[6]),
        "expiry_date": is_valid_check_digit(l2[8:14], l2[14]),
        "composite": is_valid_check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29], l2[29]),
    }
    return MrzRecord(
        format=MrzFormat.TD1,
        document_code=_strip_fillers(l1[0:2]),
        issuing_state=_strip_fillers(l1[2:5]),
        document_number=_strip_fillers(number),
        nationality=_strip_fillers(l2[15:18]),
        birth_date=l2[0:6],
        sex=l2[7],
        expiry_date=l2[8:14],
        surname=surname,
        given_names=given,
        optional_data_1=_strip_fillers(optional_1).lstrip(FILLER),
        optional_data_2=_strip_fillers(l2[18:29]),
        checks=checks,
    )
