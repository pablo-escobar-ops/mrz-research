"""Regex-biased CTC decoding with a weighted finite-state grammar (NumPy only).

Reproduces the decoding of Shi et al., "Improving Structured Text Recognition with Regular
Expression Biasing" (Microsoft, arXiv:2111.06738), adapted to MRZ lines:

* Paper (Eq. 3): ``W = argmin_W  -lambda log p(X|W) - log p(W)`` over the graph
  ``C o L o G``, where G is a word LM into which the regex enters as a class token ``$REGEX``
  whose expansion is ``T_r = S_alpha o R``: every character of a regex match costs ``alpha``
  (lower = stronger bias; ``alpha = 0`` still biases because ordinary LM paths cost > 0).
* Here an MRZ line is entirely structured text and there is no word LM, so the grammar is the
  union of a **background** path (any string over the alphabet, ``background_weight`` per
  character) and the **regex** path (``alpha`` per character). Both branches are final, so
  the decoder still reads lines the regex rejects. ``background=False`` makes the regex a hard
  constraint (the ``alpha -> -inf`` limit).
* The background costs **0** per character by default: decoding with it alone is exactly
  best-path (greedy) CTC, the unbiased baseline. A positive weight, e.g. a uniform character
  model ``ln 37``, acts as a deletion penalty: on real SVTRv2 posteriors it collapsed line
  accuracy from 47% to 2% (docs/TESTING.md, V15). So ``alpha = 0`` means no bias and the
  bias per character is ``-alpha``, matching the paper's "lower alpha = stronger bias".
* MRZ lines have a fixed length, so ``alpha`` cannot rank regex paths against each other; it
  only trades the regex branch against the background, with a total advantage of
  ``-alpha x line length`` (44 x 2 = 88 nats at the paper's ``alpha = -2``: practically a hard
  constraint). With no other LM weights, only ``alpha / lambda`` matters.

Search is a Viterbi beam search over the composition of the CTC topology (blank, label
repeats) and the grammar, in the tropical semiring, as in the paper's Kaldi decoder: a
hypothesis is ``(grammar state, last CTC label)``; paths reaching the same hypothesis keep the
cheaper one. Pruning: a cost beam, a cap on active hypotheses, and a per-frame label beam.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from mrz.core.alphabet import MRZ_ALPHABET
from mrz.ocr.codec import BLANK, Decoded
from mrz.ocr.regex_fst import Dfa, compile_regex, mrz_line_regex
from mrz.utils.config import StrictModel

_BACKGROUND = -1  # grammar state of the background loop (DFA states are >= 0)


class RegexBiasConfig(StrictModel):
    """Decoder settings (``configs/ocr/regex_bias.yaml``)."""

    alpha: float = -2.0  # per-character weight of the regex branch (paper: [-3, 0] works best)
    acoustic_weight: float = 1.0  # lambda in Eq. 3 (paper: not reported); only alpha/lambda acts
    background_weight: float = 0.0  # per-character weight of the unbiased branch (0: greedy CTC)
    background: bool = True  # False: the regex is a hard constraint
    beam: float = 10.0  # prune hypotheses costing more than best + beam
    max_active: int = 32  # keep at most this many hypotheses per frame
    label_beam: float = 8.0  # labels costing more than the frame's best + this are skipped


@dataclass(slots=True)
class DecodeStats:
    """Counters over decoded lines."""

    lines: int = 0
    regex_path: int = 0  # best path went through the regex branch
    fallback_greedy: int = 0  # hard constraint, no complete regex path: greedy result used

    def as_dict(self) -> dict[str, float]:
        """Counts and the regex-path share."""
        return {
            "lines": self.lines,
            "regex_path_rate": self.regex_path / self.lines if self.lines else 0.0,
            "fallback_greedy": self.fallback_greedy,
        }


@dataclass(slots=True)
class _Hyp:
    cost: float
    text: tuple[int, ...] = ()
    conf: tuple[float, ...] = ()


@lru_cache(maxsize=32)
def _position_dfa(line_index: int, n_lines: int, alphabet: str) -> Dfa:
    return compile_regex(mrz_line_regex(line_index, n_lines), alphabet)


@dataclass
class RegexBiasedDecoder:
    """Decodes ``(T, C)`` CTC posteriors with an optional regex grammar per line.

    Args:
        config: Decoder settings.
        alphabet: Symbols of classes ``1..C-1`` (class 0 is the CTC blank).
    """

    config: RegexBiasConfig = field(default_factory=RegexBiasConfig)
    alphabet: str = MRZ_ALPHABET
    stats: DecodeStats = field(default_factory=DecodeStats)

    def __post_init__(self) -> None:
        self._bg_weight = self.config.background_weight

    def line_dfa(self, line_index: int, n_lines: int) -> Dfa:
        """The MRZ grammar of a line position (cached)."""
        return _position_dfa(line_index, n_lines, self.alphabet)

    def decode(
        self,
        probs: npt.NDArray[np.floating],
        positions: Sequence[tuple[int, int] | None] | None = None,
    ) -> list[Decoded]:
        """Decode a batch.

        Args:
            probs: ``(B, T, C)`` class probabilities (softmax outputs).
            positions: Per line ``(line_index, n_lines)`` selecting the MRZ grammar, or
                ``None`` (whole batch or one line) for unbiased decoding.
        """
        if probs.ndim != 3 or probs.shape[2] != len(self.alphabet) + 1:
            raise ValueError(f"expected (B, T, {len(self.alphabet) + 1}), got {probs.shape}")
        out = []
        for b in range(probs.shape[0]):
            pos = None if positions is None else positions[b]
            dfa = None if pos is None else self.line_dfa(*pos)
            out.append(self.decode_line(probs[b], dfa))
        return out

    def decode_line(self, probs: npt.NDArray[np.floating], dfa: Dfa | None) -> Decoded:
        """Best path of one ``(T, C)`` posterior matrix through CTC x grammar."""
        cfg = self.config
        p = np.asarray(probs, dtype=np.float64)
        cost = -cfg.acoustic_weight * np.log(np.clip(p, 1e-30, None))
        alphabet, bg_weight = self.alphabet, self._bg_weight
        use_bg = cfg.background or dfa is None
        hyps: dict[tuple[int, int], _Hyp] = {}
        if use_bg:
            hyps[(_BACKGROUND, BLANK)] = _Hyp(0.0)
        if dfa is not None:
            hyps[(0, BLANK)] = _Hyp(0.0)
        transitions = None if dfa is None else dfa.transitions

        for t in range(cost.shape[0]):
            frame = cost[t]
            labels = np.flatnonzero(frame <= float(np.min(frame)) + cfg.label_beam).tolist()
            labels = [k for k in labels if k != BLANK]
            new: dict[tuple[int, int], _Hyp] = {}
            for (g, last), hyp in hyps.items():
                _relax(new, (g, BLANK), hyp.cost + frame[BLANK], hyp.text, hyp.conf)
                if last != BLANK:
                    _relax(new, (g, last), hyp.cost + frame[last], hyp.text, hyp.conf)
                for k in labels:
                    if k == last:
                        continue  # a repeated character needs a blank in between
                    if g == _BACKGROUND:
                        nxt, weight = _BACKGROUND, bg_weight
                    else:
                        assert transitions is not None
                        found = transitions[g].get(alphabet[k - 1])
                        if found is None:
                            continue
                        nxt, weight = found, cfg.alpha
                    _relax(
                        new,
                        (nxt, k),
                        hyp.cost + frame[k] + weight,
                        (*hyp.text, k),
                        (*hyp.conf, float(p[t, k])),
                    )
            best = min(h.cost for h in new.values())
            kept = sorted(
                ((key, h) for key, h in new.items() if h.cost <= best + cfg.beam),
                key=lambda kv: kv[1].cost,
            )[: cfg.max_active]
            hyps = dict(kept)

        self.stats.lines += 1
        finals = [
            (h.cost, g, h)
            for (g, _last), h in hyps.items()
            if g == _BACKGROUND or (dfa is not None and g in dfa.finals)
        ]
        if not finals:  # hard constraint and no complete regex path survived
            self.stats.fallback_greedy += 1
            return _greedy(p, alphabet)
        _, g, hyp = min(finals, key=lambda f: f[0])
        if g != _BACKGROUND:
            self.stats.regex_path += 1
        return Decoded("".join(alphabet[k - 1] for k in hyp.text), hyp.conf)


def _relax(
    hyps: dict[tuple[int, int], _Hyp],
    key: tuple[int, int],
    cost: float,
    text: tuple[int, ...],
    conf: tuple[float, ...],
) -> None:
    """Viterbi update: keep the cheaper path into ``key``."""
    old = hyps.get(key)
    if old is None or cost < old.cost:
        hyps[key] = _Hyp(cost, text, conf)


def _greedy(probs: npt.NDArray[np.floating], alphabet: str) -> Decoded:
    best = probs.argmax(axis=1)
    chars, conf, previous = [], [], BLANK
    for t, k in enumerate(best.tolist()):
        if k != previous and k != BLANK:
            chars.append(alphabet[k - 1])
            conf.append(float(probs[t, k]))
        previous = k
    return Decoded("".join(chars), tuple(conf))
