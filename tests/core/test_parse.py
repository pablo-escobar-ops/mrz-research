import pytest

from mrz.core import MrzFormat, MrzFormatError, infer_format, is_mrz_text, parse_mrz
from mrz.core.alphabet import validate_mrz_text
from mrz.core.errors import MrzAlphabetError

# ICAO Doc 9303 specimens (fictitious state "UTO").
TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]
TD2 = [
    "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
    "D231458907UTO7408122F1204159<<<<<<<6",
]
TD1 = [
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
]
MRVA = [
    "V<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L8988901C4XXX4009078F96121096ZE184226B<<<<<<",
]


@pytest.mark.parametrize(
    ("lines", "fmt"),
    [(TD3, MrzFormat.TD3), (TD2, MrzFormat.TD2), (TD1, MrzFormat.TD1), (MRVA, MrzFormat.MRVA)],
)
def test_infer_format(lines: list[str], fmt: MrzFormat) -> None:
    assert infer_format(lines) is fmt


def test_formats_are_distinct_members() -> None:
    # Guard against Enum aliasing of layouts with equal geometry.
    assert len(list(MrzFormat)) == 5
    assert MrzFormat.MRVA is not MrzFormat.TD3
    assert MrzFormat.TD3.line_length == MrzFormat.MRVA.line_length == 44


@pytest.mark.parametrize(
    "lines",
    [["A" * 44], ["A" * 44, "A" * 43], ["A" * 40, "A" * 40], ["A" * 30] * 2],
)
def test_infer_format_rejects_unknown_shapes(lines: list[str]) -> None:
    with pytest.raises(MrzFormatError):
        infer_format(lines)


def test_parse_td3_specimen() -> None:
    record = parse_mrz(TD3)
    assert record.format is MrzFormat.TD3
    assert record.document_code == "P"
    assert record.issuing_state == "UTO"
    assert record.surname == "ERIKSSON"
    assert record.given_names == "ANNA MARIA"
    assert record.document_number == "L898902C3"
    assert record.nationality == "UTO"
    assert (record.birth_date, record.sex, record.expiry_date) == ("740812", "F", "120415")
    assert record.optional_data_1 == "ZE184226B"
    assert set(record.checks) == {
        "document_number",
        "birth_date",
        "expiry_date",
        "personal_number",
        "composite",
    }
    assert record.is_valid
    assert record.n_valid_checks == 5


def test_parse_td2_specimen() -> None:
    record = parse_mrz(TD2)
    assert record.format is MrzFormat.TD2
    assert record.document_number == "D23145890"
    assert record.is_valid


def test_parse_td1_specimen() -> None:
    record = parse_mrz(TD1)
    assert record.format is MrzFormat.TD1
    assert record.document_number == "D23145890"
    assert record.nationality == "UTO"
    assert record.surname == "ERIKSSON"
    assert record.given_names == "ANNA MARIA"
    assert record.is_valid


def test_parse_td1_long_document_number() -> None:
    # 12-character document number: 9 chars, '<' in the check position, overflow + check digit
    # in the optional field, then a filler.
    number = "D23145890123"
    from mrz.core import compute_check_digit

    check = compute_check_digit(number)
    line1 = f"I<UTO{number[:9]}<{number[9:]}{check}<".ljust(30, "<")
    line2_body = "7408122F1204159UTO<<<<<<<<<<<"
    composite = line1[5:30] + line2_body[0:7] + line2_body[8:15] + line2_body[18:29]
    line2 = line2_body[:29] + compute_check_digit(composite)
    record = parse_mrz([line1, line2, TD1[2]])
    assert record.document_number == number
    assert record.checks["document_number"]
    assert record.is_valid


def test_parse_visa_has_no_composite() -> None:
    record = parse_mrz(MRVA)
    assert record.format is MrzFormat.MRVA
    assert "composite" not in record.checks
    assert record.is_valid


def test_single_char_error_is_reported_not_raised() -> None:
    corrupted = [TD3[0], TD3[1].replace("7408122", "7408182")]
    record = parse_mrz(corrupted)
    assert not record.checks["birth_date"]
    assert not record.checks["composite"]
    assert not record.is_valid


def test_alphabet_helpers() -> None:
    assert is_mrz_text("P<UTO0")
    assert not is_mrz_text("p<uto")
    with pytest.raises(MrzAlphabetError):
        validate_mrz_text("ABC def")
