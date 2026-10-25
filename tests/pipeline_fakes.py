"""Fake backends and a synthetic page for pipeline tests (imported by several test modules)."""

from collections import deque

import cv2
import numpy as np

from mrz.detect.preprocess import fit
from mrz.geometry.quads import project, rasterize, rect_to_quad
from mrz.ocr.codec import CtcCodec
from mrz.ocr.preprocess import DEFAULT_SPEC, OcrInputSpec

VALID = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)
INVALID = (VALID[0], VALID[1][:-1] + "9")  # wrong composite check digit
BLOCK = rect_to_quad(40, 60, 820, 60)


def page() -> np.ndarray:
    """A 900 x 240 page with the two ``VALID`` lines inside ``BLOCK``."""
    image = np.full((240, 900, 3), 230, np.uint8)
    for i, text in enumerate(VALID):
        cv2.putText(image, text, (45, 82 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
    return image


class FakeDetector:
    """Returns the mask of ``BLOCK`` (or nothing) in letterbox space."""

    input_size = 256

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.calls = 0

    def __call__(self, images: np.ndarray) -> np.ndarray:
        self.calls += 1
        assert images.dtype == np.uint8 and images.shape[1:] == (256, 256, 3)
        box = fit(900, 240, self.input_size)
        mask = rasterize([project(BLOCK, box.matrix())], 256, 256).astype(np.float32) / 255
        return np.stack([mask * (not self.empty)] * len(images))


class ScriptedRecognizer:
    """Emits the queued texts, one per line, as one-hot CTC probabilities."""

    spec: OcrInputSpec = DEFAULT_SPEC

    def __init__(self, texts: list[str]) -> None:
        self.queue = deque(texts)
        self.codec = CtcCodec()
        self.batches: list[tuple[int, ...]] = []

    def __call__(self, lines: np.ndarray) -> np.ndarray:
        self.batches.append(lines.shape)
        out = np.zeros((len(lines), 256, self.codec.num_classes), np.float32)
        out[:, :, 0] = 1.0  # blank
        for b in range(len(lines)):
            for t, index in enumerate(self.codec.encode(self.queue.popleft())):
                out[b, 2 * t] = 0.0
                out[b, 2 * t, index] = 1.0
        return out
