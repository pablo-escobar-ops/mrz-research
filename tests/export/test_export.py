from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("timm")
pytest.importorskip("segmentation_models_pytorch")

from mrz.detect.model import DetModelConfig, build_detector  # noqa: E402
from mrz.export.onnx import (  # noqa: E402
    export_detector,
    export_recognizer,
    file_size_mb,
    quantize_int8,
)
from mrz.export.parity import detector_parity, recognizer_parity  # noqa: E402
from mrz.ocr.model import OcrModelConfig, build_model  # noqa: E402
from mrz.ocr.preprocess import DEFAULT_SPEC  # noqa: E402
from mrz.pipeline.backends import OrtDetector, OrtRecognizer  # noqa: E402
from mrz.pipeline.torch_backend import TorchDetector, TorchRecognizer  # noqa: E402

pytestmark = pytest.mark.slow
CPU = torch.device("cpu")


def _images(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (90 + 10 * i, 160, 3), dtype=np.uint8) for i in range(n)]


@pytest.mark.parametrize(("arch", "size"), [("mnv3_unet", 128), ("dinov2_s", 224)])
def test_detector_export_parity(tmp_path: Path, arch: str, size: int) -> None:
    torch.manual_seed(0)
    model = build_detector(DetModelConfig(arch=arch, input_size=size, pretrained=False))
    reference = TorchDetector(model, size, CPU, amp=False)
    path = export_detector(reference, tmp_path / "det.onnx")
    exported = OrtDetector(path, threads=1, providers=["CPUExecutionProvider"])
    assert exported.input_size == size
    report = detector_parity(reference, exported, _images(3))
    assert report.n == 3
    assert report.max_abs_diff < 1e-4
    assert report.agreement > 0.999


def test_static_batch_detector_runs_batches_one_by_one(tmp_path: Path) -> None:
    model = build_detector(DetModelConfig(arch="mnv3_unet", input_size=64, pretrained=False))
    reference = TorchDetector(model, 64, CPU, amp=False)
    path = export_detector(reference, tmp_path / "static.onnx", dynamic_batch=False)
    exported = OrtDetector(path, threads=1, providers=["CPUExecutionProvider"])
    assert exported.batch_size == 1
    batch = np.zeros((2, 64, 64, 3), np.uint8)
    assert exported(batch).shape == (2, 64, 64)


def test_recognizer_export_parity_and_int8(tmp_path: Path) -> None:
    torch.manual_seed(0)
    reference = TorchRecognizer(build_model(OcrModelConfig()), DEFAULT_SPEC, CPU, amp=False)
    path = export_recognizer(reference, tmp_path / "ocr.onnx")
    exported = OrtRecognizer(path, threads=2, providers=["CPUExecutionProvider"])
    assert exported.spec == DEFAULT_SPEC
    # One line per run on the CPU: batching only multiplies peak memory there.
    assert exported.batch_size == 1
    explicit = OrtRecognizer(path, threads=2, providers=["CPUExecutionProvider"], batch_size=3)
    assert explicit.batch_size == 3
    lines = np.random.default_rng(0).uniform(-1, 1, (3, 3, 48, 1024)).astype(np.float32)
    report = recognizer_parity(reference, exported, lines)
    assert report.max_abs_diff < 1e-4
    assert report.agreement == 1.0
    probs = exported(lines)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-5)

    quantized = quantize_int8(path, tmp_path / "ocr_int8.onnx")
    assert file_size_mb(quantized) < file_size_mb(path)
    int8 = OrtRecognizer(quantized, threads=2, providers=["CPUExecutionProvider"])
    assert int8(lines).shape == probs.shape
