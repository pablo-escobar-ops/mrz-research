"""ONNX export of the deployable models, and INT8 quantization.

Exported graphs are the pipeline's inference modules (``mrz.pipeline.torch_backend``):

* detector: input ``images`` ``(B, S, S, 3)`` uint8 RGB, output ``probs`` ``(B, S, S)``;
* recognizer: input ``lines`` ``(B, 3, 48, 1024)`` float32, output ``probs`` ``(B, T, 38)``.

Spatial shapes are static and the batch axis is dynamic (``dynamic_batch=False`` gives a fully
static graph, e.g. for NNAPI / Core ML). The TorchScript-based exporter (``dynamo=False``) is
used: it handles all three architectures and needs no extra packages; ONNX Runtime applies its
graph optimisations at load time, so no separate simplifier is run.

Quantization (NOT IN PAPER): dynamic INT8 of the MatMul/Gemm weights. Activations stay float
and convolutions are not quantized (ONNX Runtime's CPU provider has no ``ConvInteger``).
Measured on a desktop CPU (4 threads): SVTRv2-T -10% latency, DINOv2-S -25%, the convolutional
MobileNetV3 U-Net unchanged. Static QDQ quantization targets mobile NPUs and needs on-device
measurement (Phase 9).
"""

import copy
from pathlib import Path

import torch
from torch import nn

from mrz.pipeline.torch_backend import TorchDetector, TorchRecognizer
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

OPSET = 17


def file_size_mb(path: Path) -> float:
    """Size of a file in MB (10^6 bytes)."""
    return path.stat().st_size / 1e6


def _export(
    module: nn.Module,
    example: torch.Tensor,
    path: Path,
    input_name: str,
    dynamic_batch: bool,
    opset: int,
) -> Path:
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    cpu = copy.deepcopy(module).cpu().float().eval()
    axes = {input_name: {0: "batch"}, "probs": {0: "batch"}} if dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(
            cpu,
            (example,),
            str(path),
            input_names=[input_name],
            output_names=["probs"],
            opset_version=opset,
            dynamic_axes=axes,
            do_constant_folding=True,
            dynamo=False,
        )
    onnx.checker.check_model(str(path))
    logger.info("exported %s (%.1f MB)", path, file_size_mb(path))
    return path


def export_detector(
    detector: TorchDetector, path: Path, dynamic_batch: bool = True, opset: int = OPSET
) -> Path:
    """Export a detector backend's module to ``path``."""
    size = detector.input_size
    example = torch.zeros((1, size, size, 3), dtype=torch.uint8)
    return _export(detector.module, example, path, "images", dynamic_batch, opset)


def export_recognizer(
    recognizer: TorchRecognizer, path: Path, dynamic_batch: bool = True, opset: int = OPSET
) -> Path:
    """Export a recognizer backend's module to ``path``."""
    spec = recognizer.spec
    example = torch.zeros((2, 3, spec.height, spec.width), dtype=torch.float32)
    return _export(recognizer.module, example, path, "lines", dynamic_batch, opset)


def quantize_int8(source: Path, target: Path) -> Path:
    """Dynamic INT8 quantization of the MatMul/Gemm weights of an exported model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(source),
        str(target),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    logger.info(
        "quantized %s -> %s (%.1f -> %.1f MB)",
        source.name,
        target.name,
        file_size_mb(source),
        file_size_mb(target),
    )
    return target
