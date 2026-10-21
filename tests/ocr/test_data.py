"""Batch collation and on-device normalisation."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mrz.ocr.codec import CtcCodec  # noqa: E402
from mrz.ocr.data import Collate  # noqa: E402
from mrz.ocr.preprocess import OcrInputSpec, pad_line, to_batch  # noqa: E402


def test_model_input_equals_to_batch() -> None:
    spec = OcrInputSpec(32, 256)
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (16, w, 3), dtype=np.uint8) for w in (40, 90, 400)]
    samples = []
    for image, text in zip(images, ("P<UTO", "L898902C36", "<<<"), strict=True):
        padded, width = pad_line(image, spec)
        samples.append((torch.from_numpy(padded), width, text))
    batch = Collate(CtcCodec())(samples)
    assert batch.images.dtype == torch.uint8
    assert batch.widths.tolist() == [80, 180, 256]
    assert batch.target_lengths.tolist() == [5, 10, 3]
    actual = batch.model_input(torch.device("cpu"))
    np.testing.assert_allclose(actual.numpy(), to_batch(images, spec), atol=1e-6)
