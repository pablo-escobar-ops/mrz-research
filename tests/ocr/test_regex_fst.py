import re

import pytest

from mrz.core.alphabet import MRZ_ALPHABET
from mrz.ocr.regex_fst import LINE_REGEXES, RegexError, compile_regex, mrz_line_regex

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)
TD2 = ("I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<", "D231458907UTO7408122F1204159<<<<<<<6")
TD1 = (
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
)
MRVA = (
    "V<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L8988901C4XXX4009078F96121096ZE184226B<<<<<<",
)


@pytest.mark.parametrize(
    ("pattern", "accepted", "rejected"),
    [
        ("AB", ["AB"], ["A", "ABB", ""]),
        ("A|B<", ["A", "B<"], ["AB", "B"]),
        ("[A-C]{2}", ["AB", "CC"], ["A", "ABC", "AD"]),
        ("[^0-9]", ["A", "<"], ["5"]),
        ("A?B", ["B", "AB"], ["AAB"]),
        ("A*", ["", "A", "AAAA"], ["B"]),
        ("(AB)+", ["AB", "ABAB"], ["", "ABA"]),
        ("A{1,3}", ["A", "AA", "AAA"], ["", "AAAA"]),
        ("A{0,2}B", ["B", "AB", "AAB"], ["AAAB"]),
        ("A{2,}", ["AA", "AAAAA"], ["A"]),
        ("(A|B){3}", ["ABA", "BBB"], ["AB", "ABAB"]),
        (".<", ["0<", "Z<"], ["<"]),
        ("\\<", ["<"], ["A"]),
    ],
)
def test_compile_regex_matches_like_python_re(
    pattern: str, accepted: list[str], rejected: list[str]
) -> None:
    dfa = compile_regex(pattern)
    for text in accepted:
        assert dfa.accepts(text), text
        assert re.fullmatch(pattern.replace("\\<", "<"), text)
    for text in rejected:
        assert not dfa.accepts(text), text


def test_dfa_is_deterministic_and_small() -> None:
    dfa = compile_regex(mrz_line_regex(1, 2))
    assert all(set(moves) <= set(MRZ_ALPHABET) for moves in dfa.transitions)
    assert dfa.n_states < 200


@pytest.mark.parametrize("bad", ["(A", "A)", "[A-", "A{2", "A{3,1}", "a", "*A", "[z]"])
def test_bad_regexes_raise(bad: str) -> None:
    with pytest.raises(RegexError):
        compile_regex(bad)


@pytest.mark.parametrize("fmt", ["TD3", "TD2", "TD1", "MRVA"])
def test_line_regexes_accept_icao_specimens(fmt: str) -> None:
    lines = {"TD3": TD3, "TD2": TD2, "TD1": TD1, "MRVA": MRVA}[fmt]
    for i, line in enumerate(lines):
        assert compile_regex(LINE_REGEXES[(fmt, i)]).accepts(line), (fmt, i)
        # The position grammar (format unknown) accepts it too.
        assert compile_regex(mrz_line_regex(i, len(lines))).accepts(line)


def test_line_regexes_reject_typical_ocr_errors() -> None:
    line2 = compile_regex(mrz_line_regex(1, 2))
    assert not line2.accepts(TD3[1].replace("7408122", "74O8122"))  # O for 0 in the birth date
    assert not line2.accepts(TD3[1][:-1])  # one character missing
    assert not line2.accepts(TD3[1].replace("UTO", "UT0"))  # 0 for O in the nationality
    line1 = compile_regex(mrz_line_regex(0, 2))
    assert not line1.accepts(TD3[0].replace("ANNA", "ANN4"))  # digit in a name
    assert not line1.accepts(TD3[1])  # a line-2 string is not a line 1


def test_unsupported_geometry() -> None:
    with pytest.raises(ValueError):
        mrz_line_regex(0, 4)
