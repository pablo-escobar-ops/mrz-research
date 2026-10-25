"""PyTorch backends and the inference modules that are exported to ONNX.

``DetectorModule`` and ``RecognizerModule`` wrap the trained networks with the input conversion
and the output activation, so the PyTorch path and the exported graphs compute the same thing.
On CUDA the backends run in fp16 autocast (as in evaluation) and copy uint8 images to the GPU
(4x less transfer than float32).
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from mrz.ocr.preprocess import OcrInputSpec


class DetectorModule(nn.Module):
    """``(B, S, S, 3)`` uint8 RGB -> ``(B, S, S)`` mask probabilities."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run the detector on letterboxed camera pixels."""
        x = images.permute(0, 3, 1, 2).float()
        return torch.sigmoid(self.model(x).float())[:, 0]


class RecognizerModule(nn.Module):
    """``(B, 3, H, W)`` normalised lines -> ``(B, T, C)`` class probabilities."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, lines: torch.Tensor) -> torch.Tensor:
        """Run the recognizer and normalise its logits."""
        return torch.softmax(self.model(lines).float(), dim=-1)


class _TorchRunner:
    def __init__(self, module: nn.Module, device: torch.device, amp: bool, batch_size: int):
        self.module = module.to(device).eval()
        self.device = device
        self.amp = amp and device.type == "cuda"
        self.batch_size = batch_size
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True  # fixed input shapes

    @torch.inference_mode()
    def run(self, batch: npt.NDArray[np.generic]) -> npt.NDArray[np.float32]:
        outputs = []
        for start in range(0, len(batch), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(batch[start : start + self.batch_size]))
            x = x.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                outputs.append(self.module(x).float().cpu().numpy())
        return np.asarray(np.concatenate(outputs), dtype=np.float32)


class TorchDetector:
    """Detector backend on a trained PyTorch model."""

    def __init__(
        self,
        model: nn.Module,
        input_size: int,
        device: torch.device | None = None,
        amp: bool = True,
        batch_size: int = 16,
    ) -> None:
        from mrz.utils.device import get_device

        self.module = DetectorModule(model)
        self._size = input_size
        self._runner = _TorchRunner(self.module, device or get_device(), amp, batch_size)

    @property
    def input_size(self) -> int:
        """Side of the square input."""
        return self._size

    def __call__(self, images: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """``(B, S, S, 3)`` uint8 RGB -> ``(B, S, S)`` probabilities."""
        return self._runner.run(images)


class TorchRecognizer:
    """Recognizer backend on a trained PyTorch model."""

    def __init__(
        self,
        model: nn.Module,
        spec: OcrInputSpec,
        device: torch.device | None = None,
        amp: bool = True,
        batch_size: int = 128,
    ) -> None:
        from mrz.utils.device import get_device

        self.module = RecognizerModule(model)
        self._spec = spec
        self._runner = _TorchRunner(self.module, device or get_device(), amp, batch_size)

    @property
    def spec(self) -> OcrInputSpec:
        """Input geometry."""
        return self._spec

    def __call__(self, lines: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """``(B, 3, H, W)`` normalised lines -> ``(B, T, C)`` probabilities."""
        return self._runner.run(lines)


def load_torch_detector(
    checkpoint: Path, device: torch.device | None = None, amp: bool = True, batch_size: int = 16
) -> TorchDetector:
    """Detector backend from a ``mrz.detect.train`` checkpoint."""
    from mrz.detect.evaluate import load_detector

    model, config = load_detector(checkpoint, device)
    return TorchDetector(model, int(config["model"]["input_size"]), device, amp, batch_size)


def load_torch_recognizer(
    checkpoint: Path, device: torch.device | None = None, amp: bool = True, batch_size: int = 128
) -> TorchRecognizer:
    """Recognizer backend from a ``mrz.ocr.train`` checkpoint."""
    from mrz.ocr.codec import CtcCodec
    from mrz.ocr.model import OcrModelConfig, build_model
    from mrz.utils.checkpoint import load_checkpoint

    state = load_checkpoint(checkpoint)
    config = state["config"]
    model = build_model(OcrModelConfig.model_validate(config["model"]), CtcCodec())
    model.load_state_dict(state["model"])
    spec = OcrInputSpec(int(config["input_height"]), int(config["input_width"]))
    return TorchRecognizer(model, spec, device, amp, batch_size)
