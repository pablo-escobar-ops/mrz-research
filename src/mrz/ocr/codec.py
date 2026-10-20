"""CTC label codec for the MRZ alphabet (NumPy only: shared by training, eval and mobile reference).

Class layout: index 0 is the CTC blank, index ``i + 1`` is ``MRZ_ALPHABET[i]``; 38 classes in
total (paper, Sec. II-C). Decoding is greedy (best path): argmax per time step, collapse repeats,
drop blanks. The paper applies no post-processing (no checksum or dictionary correction).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mrz.core.alphabet import MRZ_ALPHABET
from mrz.core.errors import MrzAlphabetError

BLANK = 0


@dataclass(frozen=True, slots=True)
class Decoded:
    """Greedy decoding of one sequence.

    Attributes:
        text: Decoded string.
        confidences: Per-character probability (max softmax at the emitting time step).
    """

    text: str
    confidences: tuple[float, ...]

    @property
    def confidence(self) -> float:
        """Product of the character confidences (1.0 for an empty string)."""
        return float(np.prod(self.confidences)) if self.confidences else 1.0


class CtcCodec:
    """Maps MRZ strings to CTC label indices and decodes network outputs."""

    def __init__(self, alphabet: str = MRZ_ALPHABET) -> None:
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet has duplicate characters")
        self.alphabet = alphabet
        self._index = {ch: i + 1 for i, ch in enumerate(alphabet)}

    @property
    def num_classes(self) -> int:
        """Number of output classes including the blank."""
        return len(self.alphabet) + 1

    def encode(self, text: str) -> list[int]:
        """Label indices of ``text`` (no blanks).

        Raises:
            MrzAlphabetError: if ``text`` contains a character outside the alphabet.
        """
        try:
            return [self._index[ch] for ch in text]
        except KeyError as exc:
            raise MrzAlphabetError(f"character {exc.args[0]!r} not in the MRZ alphabet") from exc

    def decode_indices(self, indices: Sequence[int]) -> str:
        """Collapse repeats and drop blanks from a best-path index sequence."""
        out: list[str] = []
        previous = BLANK
        for index in indices:
            if index != previous and index != BLANK:
                out.append(self.alphabet[index - 1])
            previous = index
        return "".join(out)

    def decode(self, probs: npt.NDArray[np.floating]) -> list[Decoded]:
        """Greedy-decode a batch of per-step class scores.

        Args:
            probs: ``(B, T, C)`` probabilities or logits (argmax is identical; confidences are
                only meaningful for probabilities).
        """
        if probs.ndim != 3 or probs.shape[2] != self.num_classes:
            raise ValueError(f"expected (B, T, {self.num_classes}), got {probs.shape}")
        best = probs.argmax(axis=2)
        best_p = probs.max(axis=2)
        results = []
        for indices, scores in zip(best, best_p, strict=True):
            chars: list[str] = []
            conf: list[float] = []
            previous = BLANK
            for index, score in zip(indices.tolist(), scores.tolist(), strict=True):
                if index != previous and index != BLANK:
                    chars.append(self.alphabet[index - 1])
                    conf.append(float(score))
                previous = index
            results.append(Decoded("".join(chars), tuple(conf)))
        return results
