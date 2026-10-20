import numpy as np

from mrz.ocr.preprocess import OcrInputSpec, resize_line, to_batch, to_input


def test_aspect_ratio_kept_and_right_padded() -> None:
    image = np.full((24, 100, 3), 255, np.uint8)
    x = to_input(image)
    assert x.shape == (3, 48, 1024) and x.dtype == np.float32
    assert np.allclose(x[:, :, :200], 1.0)  # white -> +1, width 100 * 48/24
    assert np.all(x[:, :, 200:] == 0.0)  # padding


def test_wide_lines_are_squeezed() -> None:
    assert resize_line(np.zeros((48, 3000, 3), np.uint8)).shape == (48, 1024, 3)


def test_custom_spec_and_batch() -> None:
    batch = to_batch([np.zeros((10, 50, 3), np.uint8)] * 2, OcrInputSpec(32, 256))
    assert batch.shape == (2, 3, 32, 256)
    assert np.allclose(batch[:, :, :, :160], -1.0)
