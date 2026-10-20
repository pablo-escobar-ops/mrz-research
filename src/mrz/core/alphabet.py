"""The ICAO 9303 MRZ character set.

The OCR dictionary uses exactly these 37 symbols (paper, Sec. II-D). The CTC blank is added by
the OCR codec, not here, so that this module stays framework-independent.
"""

from mrz.core.errors import MrzAlphabetError

FILLER = "<"
DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MRZ_ALPHABET = DIGITS + LETTERS + FILLER

_ALPHABET_SET = frozenset(MRZ_ALPHABET)


def is_mrz_text(text: str) -> bool:
    """Return True if every character of ``text`` is in the MRZ alphabet."""
    return all(ch in _ALPHABET_SET for ch in text)


def validate_mrz_text(text: str) -> None:
    """Raise ``MrzAlphabetError`` if ``text`` contains characters outside the MRZ alphabet."""
    invalid = sorted({ch for ch in text if ch not in _ALPHABET_SET})
    if invalid:
        raise MrzAlphabetError(f"invalid MRZ characters: {invalid!r}")
