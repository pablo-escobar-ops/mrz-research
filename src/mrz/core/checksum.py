"""ICAO 9303 check-digit computation (Part 3, Sec. 4.9).

Each character is mapped to a value (digits -> 0-9, A-Z -> 10-35, filler -> 0), multiplied by
the repeating weights 7, 3, 1, summed, and reduced modulo 10.
"""

from mrz.core.alphabet import DIGITS, FILLER, validate_mrz_text
from mrz.core.errors import MrzAlphabetError

_WEIGHTS = (7, 3, 1)


def char_value(ch: str) -> int:
    """Return the ICAO numeric value of a single MRZ character."""
    if ch == FILLER:
        return 0
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    raise ValueError(f"not an MRZ character: {ch!r}")


def compute_check_digit(data: str) -> str:
    """Compute the check digit of ``data`` as a single character ``"0"``-``"9"``.

    Raises:
        MrzAlphabetError: if ``data`` contains characters outside the MRZ alphabet.
    """
    validate_mrz_text(data)
    total = sum(char_value(ch) * _WEIGHTS[i % 3] for i, ch in enumerate(data))
    return str(total % 10)


def is_valid_check_digit(data: str, check: str) -> bool:
    """Return True if ``check`` is the correct check digit for ``data``.

    A filler ``<`` is accepted where it stands for an unused optional field, i.e. when ``data``
    itself consists only of fillers (ICAO allows ``<`` as check digit in that case). Any
    non-MRZ character makes the check fail instead of raising, so that noisy OCR output can be
    validated safely.
    """
    if len(check) != 1:
        return False
    try:
        expected = compute_check_digit(data)
    except MrzAlphabetError:
        return False
    if check == FILLER:
        return set(data) <= {FILLER}
    return check in DIGITS and check == expected
