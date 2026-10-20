"""Syn-MRZ line generator: random valid MRZ content rendered as degraded OCR-B line images."""

import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pydantic import Field

from mrz.core import MrzFormat
from mrz.synth.content import MrzContentConfig, generate_mrz, sample_format
from mrz.synth.render import RGB, RenderParams, render_line
from mrz.utils.config import StrictModel


class SynthConfig(StrictModel):
    """Settings for ``configs/synth/*.yaml``."""

    # TD3 dominates the public sets; TD1 matters for ID cards (and the private domain).
    format_weights: dict[MrzFormat, float] = Field(
        default_factory=lambda: {
            MrzFormat.TD3: 0.45,
            MrzFormat.TD1: 0.30,
            MrzFormat.TD2: 0.15,
            MrzFormat.MRVA: 0.05,
            MrzFormat.MRVB: 0.05,
        }
    )
    render: RenderParams = RenderParams()


class SyntheticLineGenerator:
    """Infinite, seeded stream of ``(RGB line image, text)`` pairs.

    One MRZ record is generated at a time and all its lines are emitted (with independently
    sampled rendering), so line-position statistics match real documents.
    """

    def __init__(self, font_paths: list[Path], config: SynthConfig | None = None, seed: int = 0):
        if not font_paths:
            raise ValueError("at least one font file is required")
        self.font_paths = font_paths
        self.config = config or SynthConfig()
        self._py_rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self._content = MrzContentConfig()
        self._formats = list(self.config.format_weights.items())

    def records(self) -> Iterator[tuple[str, ...]]:
        """Endless random MRZ records (text only)."""
        while True:
            fmt = sample_format(self._py_rng, self._formats)
            yield generate_mrz(self._py_rng, fmt, self._content)

    def __iter__(self) -> Iterator[tuple[RGB, str]]:
        for lines in self.records():
            for text in lines:
                font = self.font_paths[int(self._np_rng.integers(len(self.font_paths)))]
                yield render_line(text, font, self.config.render, self._np_rng), text
