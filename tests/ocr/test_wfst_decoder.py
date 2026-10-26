import numpy as np
import pytest

from ctc_fakes import LINE2, C, posteriors
from mrz.ocr.codec import CtcCodec
from mrz.ocr.regex_fst import compile_regex, mrz_line_regex
from mrz.ocr.wfst_decoder import RegexBiasConfig, RegexBiasedDecoder


@pytest.mark.parametrize(
    "config",
    [
        RegexBiasConfig(beam=1e9, max_active=10_000, label_beam=1e9),  # exhaustive search
        RegexBiasConfig(),  # default pruning
    ],
)
def test_unbiased_decoding_is_greedy(config: RegexBiasConfig) -> None:
    # The baseline: with a zero-cost background and no grammar, Viterbi = best-path CTC.
    rng = np.random.default_rng(0)
    codec = CtcCodec()
    decoder = RegexBiasedDecoder(config)
    for _ in range(20):
        logits = rng.normal(size=(40, C)) * 3
        logits[:, 0] += 2  # blank-heavy, like a real CTC model
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        assert decoder.decode(probs[None])[0].text == codec.decode(probs[None])[0].text


def test_bias_fixes_a_letter_digit_confusion() -> None:
    # Birth date "740812" read with an O instead of the 0 at position 15 (O wins greedily).
    probs = posteriors(LINE2, {15: ("O", 0.5)})
    greedy = CtcCodec().decode(probs[None])[0].text
    assert greedy == LINE2[:15] + "O" + LINE2[16:]
    biased = RegexBiasedDecoder(RegexBiasConfig(alpha=-2.0))
    assert biased.decode(probs[None], [(1, 2)])[0].text == LINE2
    assert biased.stats.regex_path == 1
    # Without a grammar for the line, the same decoder reads it like greedy.
    assert biased.decode(probs[None])[0].text == greedy


def test_no_bias_keeps_the_acoustically_better_reading() -> None:
    probs = posteriors(LINE2, {15: ("O", 0.5)})
    # alpha above the background weight (0): the regex branch costs more, so greedy wins.
    off = RegexBiasedDecoder(RegexBiasConfig(alpha=1.0))
    assert off.decode(probs[None], [(1, 2)])[0].text == LINE2[:15] + "O" + LINE2[16:]
    assert off.stats.regex_path == 0


def test_bias_strength_is_alpha_times_line_length() -> None:
    # A confident digit in a name (outside the grammar): ~9 nats of acoustic evidence.
    # The regex branch saves -alpha per character over the whole 44-character line, so the
    # paper's alpha = -2 (88 nats) overrides it: whole-line biasing acts as a hard constraint...
    line1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    odd = line1[:15] + "4" + line1[16:]
    probs = posteriors(odd)
    strong = RegexBiasedDecoder(RegexBiasConfig(alpha=-2.0, label_beam=12.0))
    assert strong.decode(probs[None], [(0, 2)])[0].text == line1
    # ...while alpha = -0.1 (4.4 nats in total) keeps the evidence: a soft bias.
    soft = RegexBiasedDecoder(RegexBiasConfig(alpha=-0.1))
    assert soft.decode(probs[None], [(0, 2)])[0].text == odd


def test_hard_constraint_and_fallback() -> None:
    line1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    odd = line1[:15] + "4" + line1[16:]
    hard = RegexBiasedDecoder(RegexBiasConfig(background=False, label_beam=12.0))
    out = hard.decode(posteriors(odd)[None], [(0, 2)])[0].text
    assert compile_regex(mrz_line_regex(0, 2)).accepts(out) and out != odd
    # Too short for any complete regex path: the greedy reading is returned.
    short = hard.decode(posteriors("P<UTO")[None], [(0, 2)])[0]
    assert short.text == "P<UTO" and hard.stats.fallback_greedy == 1


def test_confidences_and_repeats() -> None:
    decoder = RegexBiasedDecoder()
    out = decoder.decode(posteriors("<<A")[None])[0]
    assert out.text == "<<A"  # repeated characters survive (blank between them)
    assert len(out.confidences) == 3 and all(0.8 < c <= 1 for c in out.confidences)


@pytest.mark.parametrize("max_active", [4, 16])
def test_tight_pruning_still_finds_the_clear_reading(max_active: int) -> None:
    decoder = RegexBiasedDecoder(RegexBiasConfig(max_active=max_active, beam=8.0))
    assert decoder.decode(posteriors(LINE2)[None], [(1, 2)])[0].text == LINE2


def test_shape_check() -> None:
    with pytest.raises(ValueError):
        RegexBiasedDecoder().decode(np.zeros((1, 5, 7)))


def test_label_beam_limits_what_the_bias_can_recover() -> None:
    # The grammar can only choose among labels the recognizer ranks within label_beam nats of
    # its best label in that frame: here the right letter is 9.1 nats down, so the default beam
    # (8) never proposes it and the line keeps the greedy reading (paper: pruning limits gains).
    line1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    odd = line1[:15] + "4" + line1[16:]
    narrow = RegexBiasedDecoder(RegexBiasConfig(alpha=-2.0))
    assert narrow.decode(posteriors(odd)[None], [(0, 2)])[0].text == odd
    assert narrow.stats.regex_path == 0
