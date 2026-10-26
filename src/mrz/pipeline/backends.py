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


def _batch_size(session: Any, requested: int | None, gpu_default: int) -> int:
    """Items per ``session.run``: 1 for static-batch graphs and, by default, on the CPU.

    On the CPU provider a batch does not raise throughput (the attention layers are memory
    bound: SVTRv2-T takes 323 ms/line at batch 1 and 533 ms/line at batch 8) but multiplies the
    peak memory: 40 OCR lines in one call need ~13.7 GB, more than a Colab VM has.
    """
    if isinstance(session.get_inputs()[0].shape[0], int):
        return 1
    if requested is not None:
        return requested
    return gpu_default if session.get_providers()[0] != "CPUExecutionProvider" else 1


class OrtDetector:
    """Detector running an exported ``.onnx`` model.

    Args:
        path: ``.onnx`` file.
        threads: Intra-op threads (0: ONNX Runtime's default).
        providers: Execution providers (default: CUDA if available, then CPU).
        batch_size: Images per run (default: 1 on the CPU, 8 on a GPU).
    """

    def __init__(
        self,
        path: Path,
        threads: int = 0,
        providers: list[str] | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.session = ort_session(path, threads, providers)
        self._input = self.session.get_inputs()[0]
        self._size = int(self._input.shape[1])
        self.batch_size = _batch_size(self.session, batch_size, gpu_default=8)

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
    """Recognizer running an exported ``.onnx`` model.

    Args:
        path: ``.onnx`` file.
        threads: Intra-op threads (0: ONNX Runtime's default).
        providers: Execution providers (default: CUDA if available, then CPU).
        batch_size: Lines per run (default: 1 on the CPU, 64 on a GPU).
    """

    def __init__(
        self,
        path: Path,
        threads: int = 0,
        providers: list[str] | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.session = ort_session(path, threads, providers)
        self._input = self.session.get_inputs()[0]
        _, _, height, width = self._input.shape
        self._spec = OcrInputSpec(int(height), int(width))
        self.batch_size = _batch_size(self.session, batch_size, gpu_default=64)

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
