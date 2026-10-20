import pytest

from mrz.core import MrzAlphabetError, compute_check_digit, is_valid_check_digit
from mrz.core.checksum import char_value


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        # ICAO 9303 Part 3 / specimen documents
        ("L898902C3", "6"),
        ("740812", "2"),
        ("120415", "9"),
        ("ZE184226B<<<<<", "1"),
        ("D23145890", "7"),
        ("", "0"),
        ("<<<<<<", "0"),
    ],
)
def test_compute_check_digit_matches_icao_examples(data: str, expected: str) -> None:
    assert compute_check_digit(data) == expected


def test_char_values() -> None:
    assert [char_value(c) for c in "09AZ<"] == [0, 9, 10, 35, 0]
    with pytest.raises(ValueError):
        char_value("a")


def test_compute_rejects_non_mrz_characters() -> None:
    with pytest.raises(MrzAlphabetError):
        compute_check_digit("ab12")


def test_is_valid_check_digit() -> None:
    assert is_valid_check_digit("740812", "2")
    assert not is_valid_check_digit("740812", "3")
    assert not is_valid_check_digit("740812", "")
    assert not is_valid_check_digit("740812", "22")
    assert not is_valid_check_digit("74 812", "2")  # noisy OCR output never raises
    assert not is_valid_check_digit("740812", "A")


def test_filler_check_digit_only_for_empty_field() -> None:
    assert is_valid_check_digit("<<<<<<<<<<<<<<", "<")
    assert is_valid_check_digit("<<<<<<<<<<<<<<", "0")
    assert not is_valid_check_digit("ZE184226B<<<<<", "<")


def test_single_substitution_in_digit_field_is_detected() -> None:
    # 7-3-1 weighting detects every single-digit substitution.
    data = "740812"
    check = compute_check_digit(data)
    for i, original in enumerate(data):
        for replacement in "0123456789":
            if replacement == original:
                continue
            mutated = data[:i] + replacement + data[i + 1 :]
            assert not is_valid_check_digit(mutated, check)
