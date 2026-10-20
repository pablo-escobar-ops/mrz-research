import numpy as np
import pytest

from mrz.core.errors import MrzAlphabetError
from mrz.ocr.codec import BLANK, CtcCodec


def test_layout() -> None:
    codec = CtcCodec()
    assert codec.num_classes == 38
    assert codec.encode("0A<") == [1, 11, 37]


def test_encode_rejects_foreign_characters() -> None:
    with pytest.raises(MrzAlphabetError):
        CtcCodec().encode("abc")


def test_decode_collapses_repeats_and_drops_blanks() -> None:
    codec = CtcCodec()
    a, b, filler = codec.encode("AB<")
    path = [BLANK, a, a, BLANK, a, b, b, filler, filler, BLANK, filler]
    assert codec.decode_indices(path) == "AAB<<"


def test_decode_probabilities_with_confidence() -> None:
    codec = CtcCodec()
    probs = np.full((1, 4, codec.num_classes), 0.01, dtype=np.float32)
    for t, index in enumerate([11, 11, BLANK, 12]):  # "A", "A", blank, "B"
        probs[0, t, index] = 0.9 if t != 3 else 0.6
    (decoded,) = codec.decode(probs)
    assert decoded.text == "AB"
    assert decoded.confidences == pytest.approx((0.9, 0.6))
    assert decoded.confidence == pytest.approx(0.54)


def test_decode_checks_shape() -> None:
    with pytest.raises(ValueError):
        CtcCodec().decode(np.zeros((2, 5, 10), np.float32))
