import random
from collections import Counter

import pytest

from mrz.core import MRZ_ALPHABET, MrzFormat, infer_format, parse_mrz
from mrz.synth.content import ISSUERS, generate_mrz, name_field, sample_format


@pytest.mark.parametrize("fmt", list(MrzFormat))
def test_generated_mrz_is_icao_valid(fmt: MrzFormat) -> None:
    rng = random.Random(fmt.value)
    for _ in range(500):
        lines = generate_mrz(rng, fmt)
        assert infer_format(lines) is fmt
        record = parse_mrz(lines)
        assert record.is_valid, (lines, record.checks)
        assert all(set(line) <= set(MRZ_ALPHABET) for line in lines)


def test_generation_is_deterministic() -> None:
    a = [generate_mrz(random.Random(42), MrzFormat.TD3) for _ in range(3)]
    b = [generate_mrz(random.Random(42), MrzFormat.TD3) for _ in range(3)]
    assert a == b


def test_name_field_layout() -> None:
    rng = random.Random(0)
    for _ in range(200):
        value = name_field(rng, 39, max_parts=4)
        assert len(value) == 39
        assert not value.startswith("<")
        assert set(value) <= set(MRZ_ALPHABET)


def test_issuers_are_three_mrz_chars() -> None:
    assert len(ISSUERS) > 200
    assert all(len(code) == 3 and set(code) <= set(MRZ_ALPHABET) for code in ISSUERS)
    assert len(set(ISSUERS)) == len(ISSUERS)


def test_sample_format_follows_weights() -> None:
    rng = random.Random(1)
    counts = Counter(
        sample_format(rng, [(MrzFormat.TD3, 0.8), (MrzFormat.TD1, 0.2)]) for _ in range(5000)
    )
    assert set(counts) == {MrzFormat.TD3, MrzFormat.TD1}
    assert 0.75 < counts[MrzFormat.TD3] / 5000 < 0.85
