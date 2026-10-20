"""Renderer tests. They need the OCR-B font (not vendored): set MRZ_FONT_DIR or place the .otf
files in ``data/fonts`` (e.g. via ``mrz.synth.fonts.ensure_ocrb(Path("data/fonts"))``)."""

import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from mrz.synth.generator import SynthConfig, SyntheticLineGenerator
from mrz.synth.render import RenderParams, render_line

_FONT_DIR = Path(os.environ.get("MRZ_FONT_DIR", Path(__file__).parents[2] / "data" / "fonts"))
FONTS = sorted(_FONT_DIR.glob("ocrb*.otf"))
pytestmark = pytest.mark.skipif(not FONTS, reason=f"OCR-B fonts not found in {_FONT_DIR}")


def test_render_line_output() -> None:
    image = render_line("P<UTOERIKSSON<<ANNA", FONTS[0], RenderParams(), np.random.default_rng(0))
    assert image.dtype == np.uint8
    assert image.ndim == 3 and image.shape[2] == 3
    assert image.shape[1] > 4 * image.shape[0]  # a wide line


def test_render_is_deterministic() -> None:
    params = RenderParams()
    a = render_line("L898902C36", FONTS[0], params, np.random.default_rng(3))
    b = render_line("L898902C36", FONTS[0], params, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)


def test_clean_render_has_dark_text_on_light_paper() -> None:
    clean = RenderParams(
        ink_value=(0, 0),
        paper_value=(255, 255),
        p_color_cast=0.0,
        p_gradient=0.0,
        texture_noise=(0, 0),
        p_gaussian_blur=0.0,
        p_motion_blur=0.0,
        sensor_noise=(0, 0),
        p_downscale=0.0,
        p_jpeg=0.0,
        margin_y=(0.2, 0.2),
    )
    image = render_line("<<<<0000", FONTS[0], clean, np.random.default_rng(0))
    assert image.min() < 40
    assert image.max() == 255


def test_generator_emits_whole_records() -> None:
    generator = SyntheticLineGenerator(FONTS, SynthConfig(), seed=0)
    samples = list(islice(iter(generator), 12))
    assert all(isinstance(text, str) and len(text) in (30, 36, 44) for _, text in samples)
    again = list(islice(iter(SyntheticLineGenerator(FONTS, SynthConfig(), seed=0)), 12))
    assert [t for _, t in samples] == [t for _, t in again]
