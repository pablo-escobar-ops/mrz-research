"""ICAO 9303 MRZ domain logic. Pure Python: no numpy/torch, portable to mobile."""

from mrz.core.alphabet import FILLER, MRZ_ALPHABET, is_mrz_text, validate_mrz_text
from mrz.core.checksum import compute_check_digit, is_valid_check_digit
from mrz.core.errors import MrzAlphabetError, MrzError, MrzFormatError
from mrz.core.formats import MAX_LINE_LENGTH, MrzFormat, infer_format
from mrz.core.parse import MrzRecord, parse_mrz

__all__ = [
    "FILLER",
    "MAX_LINE_LENGTH",
    "MRZ_ALPHABET",
    "MrzAlphabetError",
    "MrzError",
    "MrzFormat",
    "MrzFormatError",
    "MrzRecord",
    "compute_check_digit",
    "infer_format",
    "is_mrz_text",
    "is_valid_check_digit",
    "parse_mrz",
    "validate_mrz_text",
]
