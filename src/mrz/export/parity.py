"""PyTorch <-> ONNX Runtime parity (CLAUDE.md: every deployable model needs one).

Both checks run on real inputs: letterboxed test images for the detector, pipeline line crops
for the recognizer. Besides the raw probability difference they report what the pipeline
actually consumes: the thresholded mask (IoU) and the decoded strings (exact agreement).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mrz.detect.preprocess import letterbox
from mrz.ocr.codec import CtcCodec
from mrz.pipeline.backends import Detector, Recognizer


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Agreement of two backends on the same inputs.

    Attributes:
        n: Number of inputs.
        max_abs_diff: Largest absolute probability difference.
        mean_abs_diff: Mean absolute probability difference.
        agreement: Detector: mean IoU of the thresholded masks. Recognizer: share of lines
            decoded to the same string.
    """

    n: int
    max_abs_diff: float
    mean_abs_diff: float
    agreement: float


def detector_parity(
    reference: Detector,
    candidate: Detector,
    images: Sequence[npt.NDArray[np.uint8]],
    threshold: float = 0.5,
) -> ParityReport:
    """Compare two detector backends on ``(H, W, 3)`` RGB images."""
    batch = np.stack([letterbox(image, reference.input_size)[0] for image in images])
    a, b = reference(batch), candidate(batch)
    ious = []
    for pa, pb in zip(a >= threshold, b >= threshold, strict=True):
        union = np.logical_or(pa, pb).sum()
        ious.append(1.0 if union == 0 else float(np.logical_and(pa, pb).sum() / union))
    diff = np.abs(a - b)
    return ParityReport(len(images), float(diff.max()), float(diff.mean()), float(np.mean(ious)))


def recognizer_parity(
    reference: Recognizer, candidate: Recognizer, lines: npt.NDArray[np.float32]
) -> ParityReport:
    """Compare two recognizer backends on ``(N, 3, H, W)`` normalised line inputs."""
    codec = CtcCodec()
    a, b = reference(lines), candidate(lines)
    texts_a = [d.text for d in codec.decode(a)]
    texts_b = [d.text for d in codec.decode(b)]
    same = np.mean([x == y for x, y in zip(texts_a, texts_b, strict=True)])
    diff = np.abs(a - b)
    return ParityReport(len(lines), float(diff.max()), float(diff.mean()), float(same))
