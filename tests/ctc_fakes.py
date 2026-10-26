"""Synthetic CTC posteriors with known contents (shared by the decoding tests)."""

import numpy as np

from mrz.core.alphabet import MRZ_ALPHABET

LINE1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
LINE2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
C = len(MRZ_ALPHABET) + 1
IDX = {ch: i + 1 for i, ch in enumerate(MRZ_ALPHABET)}


def posteriors(text: str, confusions: dict[int, tuple[str, float]] | None = None) -> np.ndarray:
    """CTC posteriors emitting ``text``: per character one label frame and one blank frame.

    ``confusions[i] = (other, p)`` gives character ``i``'s frame probability ``p`` for ``other``
    (and ``0.9 - p`` for the true character).
    """
    confusions = confusions or {}
    frames = []
    for i, ch in enumerate(text):
        f = np.full(C, 1e-4)
        if i in confusions:
            other, p = confusions[i]
            f[IDX[other]] = p
            f[IDX[ch]] = 0.9 - p
        else:
            f[IDX[ch]] = 0.9
        frames.append(f / f.sum())
        blank = np.full(C, 1e-4)
        blank[0] = 0.98
        frames.append(blank / blank.sum())
    return np.stack(frames)
