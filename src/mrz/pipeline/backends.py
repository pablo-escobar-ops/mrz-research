"""Model backends behind one interface, so the pipeline never branches on the runtime.

* **Detector**: ``(B, S, S, 3)`` uint8 RGB (the letterboxed image) -> ``(B, S, S)`` float32
  mask probabilities.
* **Recognizer**: ``(B, 3, H, W)`` float32 (``mrz.ocr.preprocess.to_input``) -> ``(B, T, C)``
  float32 class probabilities.

The ONNX models are exported from exactly the torch modules used here
(``mrz.pipeline.torch_backend``), with the uint8 -> float conversion, the sigmoid and the
softmax inside the graph, so a mobile app feeds camera pixels and reads probabilities.
This module needs neither torch nor onnxruntime; the implementations import them lazily.
"""

from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from mrz.ocr.preprocess import OcrInputSpec


class Detector(Protocol):
    """Mask detector backend."""

    @property
    def input_size(self) -> int:
        """Side of the square input."""
        ...

    def __call__(self, images: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """``(B, S, S, 3)`` uint8 RGB -> ``(B, S, S)`` probabilities."""
        ...


class Recognizer(Protocol):
    """Line recognizer backend."""

    @property
    def spec(self) -> OcrInputSpec:
        """Input geometry."""
        ...

    def __call__(self, lines: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """``(B, 3, H, W)`` normalised lines -> ``(B, T, C)`` probabilities."""
        ...


def ort_session(
    path: Path, threads: int = 0, providers: list[str] | None = None
) -> Any:  # onnxruntime.InferenceSession (untyped)
    """ONNX Runtime session with full graph optimisation.

    Args:
        path: ``.onnx`` file.
        threads: Intra-op threads (0: ONNX Runtime's default, one per physical core).
        providers: Execution providers (default: CUDA if available, then CPU).
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if providers is None:
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return ort.InferenceSession(str(path), options, providers=providers)


def _batches(n: int, size: int) -> list[slice]:
    return [slice(i, min(n, i + size)) for i in range(0, n, size)]


class OrtDetector:
    """Detector running an exported ``.onnx`` model."""

    def __init__(
        self, path: Path, threads: int = 0, providers: list[str] | None = None, batch_size: int = 8
    ) -> None:
        self.session = ort_session(path, threads, providers)
        self._input = self.session.get_inputs()[0]
        self._size = int(self._input.shape[1])
        self._static_batch = isinstance(self._input.shape[0], int)
        self.batch_size = 1 if self._static_batch else batch_size

    @property
    def input_size(self) -> int:
        """Side of the square input."""
        return self._size

    def __call__(self, images: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """``(B, S, S, 3)`` uint8 RGB -> ``(B, S, S)`` probabilities."""
        out = [
            self.session.run(None, {self._input.name: np.ascontiguousarray(images[s])})[0]
            for s in _batches(len(images), self.batch_size)
        ]
        return np.asarray(np.concatenate(out), dtype=np.float32)


class OrtRecognizer:
    """Recognizer running an exported ``.onnx`` model."""

    def __init__(
        self, path: Path, threads: int = 0, providers: list[str] | None = None, batch_size: int = 64
    ) -> None:
        self.session = ort_session(path, threads, providers)
        self._input = self.session.get_inputs()[0]
        _, _, height, width = self._input.shape
        self._spec = OcrInputSpec(int(height), int(width))
        self.batch_size = 1 if isinstance(self._input.shape[0], int) else batch_size

    @property
    def spec(self) -> OcrInputSpec:
        """Input geometry."""
        return self._spec

    def __call__(self, lines: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """``(B, 3, H, W)`` normalised lines -> ``(B, T, C)`` probabilities."""
        out = [
            self.session.run(None, {self._input.name: np.ascontiguousarray(lines[s])})[0]
            for s in _batches(len(lines), self.batch_size)
        ]
        return np.asarray(np.concatenate(out), dtype=np.float32)
