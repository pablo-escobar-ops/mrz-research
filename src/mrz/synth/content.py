"""Random, ICAO-valid MRZ content (Syn-MRZ text side).

Every generated MRZ has correct check digits, so ``mrz.core.parse_mrz(lines).is_valid`` holds.
Field values are random but follow realistic distributions (filler runs in names, digit-heavy
document numbers, plausible dates), because the recognizer should learn MRZ statistics rather
than any particular person's data. Pure Python, seeded by the caller's ``random.Random``.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from mrz.core import FILLER, MrzFormat, compute_check_digit

# ISO 3166-1 alpha-3 codes plus ICAO-specific codes (D, UTO, XXA..., EUE, UNO, ...).
_ISSUER_CODES = """
AFG ALB DZA AND AGO ATG ARG ARM AUS AUT AZE BHS BHR BGD BRB BLR BEL BLZ BEN BTN BOL BIH
BWA BRA BRN BGR BFA BDI CPV KHM CMR CAN CAF TCD CHL CHN COL COM COG COD CRI CIV HRV CUB
CYP CZE DNK DJI DMA DOM ECU EGY SLV GNQ ERI EST SWZ ETH FJI FIN FRA GAB GMB GEO D<< GHA
GRC GRD GTM GIN GNB GUY HTI HND HUN ISL IND IDN IRN IRQ IRL ISR ITA JAM JPN JOR KAZ KEN
KIR PRK KOR KWT KGZ LAO LVA LBN LSO LBR LBY LIE LTU LUX MDG MWI MYS MDV MLI MLT MHL MRT
MUS MEX FSM MDA MCO MNG MNE MAR MOZ MMR NAM NRU NPL NLD NZL NIC NER NGA MKD NOR OMN PAK
PLW PSE PAN PNG PRY PER PHL POL PRT QAT ROU RUS RWA KNA LCA VCT WSM SMR STP SAU SEN SRB
SYC SLE SGP SVK SVN SLB SOM ZAF SSD ESP LKA SDN SUR SWE CHE SYR TWN TJK TZA THA TLS TGO
TON TTO TUN TUR TKM TUV UGA UKR ARE GBR USA URY UZB VUT VAT VEN VNM YEM ZMB ZWE HKG MAC
RKS GBD GBN GBO GBP GBS XOM UTO EUE UNO UNA UNK XXA XXB XXC XXX
"""
ISSUERS: tuple[str, ...] = tuple(_ISSUER_CODES.split())
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_DIGITS = "0123456789"
_ALNUM = _DIGITS + _LETTERS
_VOWELS = "AEIOUY"
_CONSONANTS = "BCDFGHJKLMNPRSTVWZXQ"

_DOC_CODES: dict[MrzFormat, tuple[str, ...]] = {
    MrzFormat.TD3: ("P<", "P<", "P<", "PA", "PC", "PD", "PO", "PS", "PM"),
    MrzFormat.TD2: ("I<", "ID", "IR", "AC", "C<", "A<"),
    MrzFormat.TD1: ("I<", "ID", "IR", "IP", "AC", "C<", "A<"),
    MrzFormat.MRVA: ("V<", "VA", "VB"),
    MrzFormat.MRVB: ("V<", "VA", "VB"),
}


@dataclass(frozen=True, slots=True)
class MrzContentConfig:
    """Probabilities shaping the generated content."""

    p_filler_issuer_code: float = 0.03  # e.g. "D<<" (Germany)
    p_alnum_document_number: float = 0.5
    p_short_document_number: float = 0.2  # number shorter than its field, padded with fillers
    p_empty_optional: float = 0.6
    p_unknown_sex: float = 0.03
    max_name_parts: int = 4


def _name_word(rng: random.Random) -> str:
    syllables = rng.randint(1, 4)
    word = "".join(rng.choice(_CONSONANTS) + rng.choice(_VOWELS) for _ in range(syllables))
    if rng.random() < 0.4:
        word += rng.choice(_CONSONANTS)
    return word


def name_field(rng: random.Random, width: int, max_parts: int) -> str:
    """``SURNAME<<GIVEN<NAMES`` padded/truncated to ``width`` (ICAO truncation: cut at the end)."""
    surname = FILLER.join(_name_word(rng) for _ in range(rng.choices((1, 2, 3), (70, 25, 5))[0]))
    given = FILLER.join(_name_word(rng) for _ in range(rng.randint(0, max_parts - 1)))
    value = surname + (FILLER * 2 + given if given else "")
    return value[:width].ljust(width, FILLER)


def _date(rng: random.Random) -> str:
    year, month = rng.randint(0, 99), rng.randint(1, 12)
    day = rng.randint(1, 28 if month == 2 else 30 if month in (4, 6, 9, 11) else 31)
    return f"{year:02d}{month:02d}{day:02d}"


def _document_number(rng: random.Random, width: int, cfg: MrzContentConfig) -> str:
    alphabet = _ALNUM if rng.random() < cfg.p_alnum_document_number else _DIGITS
    length = (
        rng.randint(max(5, width - 3), width - 1)
        if rng.random() < cfg.p_short_document_number
        else width
    )
    return "".join(rng.choice(alphabet) for _ in range(length)).ljust(width, FILLER)


def _optional(rng: random.Random, width: int, cfg: MrzContentConfig) -> str:
    if rng.random() < cfg.p_empty_optional:
        return FILLER * width
    length = rng.randint(1, width)
    alphabet = rng.choice((_DIGITS, _ALNUM))
    return "".join(rng.choice(alphabet) for _ in range(length)).ljust(width, FILLER)


def _issuer(rng: random.Random, cfg: MrzContentConfig) -> str:
    if rng.random() < cfg.p_filler_issuer_code:
        return "D<<"
    return rng.choice(ISSUERS)


def _check(field: str) -> str:
    return compute_check_digit(field)


def generate_mrz(
    rng: random.Random, fmt: MrzFormat, cfg: MrzContentConfig | None = None
) -> tuple[str, ...]:
    """Generate one complete, check-digit-valid MRZ of layout ``fmt``."""
    cfg = cfg or MrzContentConfig()
    code = rng.choice(_DOC_CODES[fmt])
    issuer, nationality = _issuer(rng, cfg), _issuer(rng, cfg)
    birth, expiry = _date(rng), _date(rng)
    sex = FILLER if rng.random() < cfg.p_unknown_sex else rng.choice("MF")
    width = fmt.line_length

    if fmt is MrzFormat.TD1:
        number = _document_number(rng, 9, cfg)
        opt1, opt2 = _optional(rng, 15, cfg), _optional(rng, 11, cfg)
        line1 = f"{code}{issuer}{number}{_check(number)}{opt1}"
        line2_body = f"{birth}{_check(birth)}{sex}{expiry}{_check(expiry)}{nationality}{opt2}"
        composite = line1[5:30] + line2_body[0:7] + line2_body[8:15] + line2_body[18:29]
        line3 = name_field(rng, 30, cfg.max_name_parts)
        return line1, line2_body + _check(composite), line3

    line1 = f"{code}{issuer}{name_field(rng, width - 5, cfg.max_name_parts)}"
    number = _document_number(rng, 9, cfg)
    head = (
        f"{number}{_check(number)}{nationality}{birth}{_check(birth)}{sex}{expiry}{_check(expiry)}"
    )
    if fmt is MrzFormat.TD3:
        personal = _optional(rng, 14, cfg)
        personal_check = (
            FILLER if set(personal) == {FILLER} and rng.random() < 0.5 else _check(personal)
        )
        body = head + personal + personal_check
    elif fmt.is_visa:
        return line1, head + _optional(rng, width - 28, cfg)
    else:  # TD2
        body = head + _optional(rng, width - 29, cfg)
    composite = body[0:10] + body[13:20] + body[21:]
    return line1, body + _check(composite)


def sample_format(rng: random.Random, weights: Sequence[tuple[MrzFormat, float]]) -> MrzFormat:
    """Draw a layout according to ``weights``."""
    formats, probs = zip(*weights, strict=True)
    choice: MrzFormat = rng.choices(formats, probs)[0]
    return choice
