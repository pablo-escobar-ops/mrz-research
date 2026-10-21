"""The two detector candidates (paper, Sec. II-B; CLAUDE.md: DINOv2-S vs. MobileNetV3 U-Net).

Both share one interface, so training, evaluation, export and the pipeline never branch on the
architecture: input ``(B, 3, S, S)`` float RGB in ``[0, 255]`` (the letterboxed image, see
``mrz.detect.preprocess``), output ``(B, 1, S, S)`` mask logits. Normalisation, and the gray
conversion of the U-Net, are part of the model, so they are exported to ONNX with it.

* **DINOv2-S** (paper's practical pick): frozen ViT-S/14 (``timm``
  ``vit_small_patch14_dinov2.lvd142m``, 22.1M params) at 518 x 518 RGB plus a light trained
  head. The paper reports 1.36M trainable parameters but not the head design (NOT IN PAPER).
  Ours: the normalised patch tokens of the last 4 blocks are concatenated (4 x 384 channels at
  1/14 resolution), projected to 256 channels, refined by a 3x3 conv, then upsampled twice
  (x2, conv; x2, conv) to 1/3.5 resolution, classified by a 1x1 conv and bilinearly upsampled
  to the input size: 1.35M trainable parameters.
* **MobileNetV3-Large U-Net** (mobile-sized): ``segmentation_models_pytorch`` U-Net with the
  ``timm`` MobileNetV3-Large-100 encoder, ImageNet weights, 384 x 384 gray input like the
  paper's U-Net. The decoder width is NOT IN PAPER (default ``(128, 64, 32, 16, 16)``).
"""

from typing import Any, Literal

import torch
import torch.nn.functional as F  # noqa: N812
from pydantic import model_validator
from torch import nn

from mrz.utils.config import StrictModel

DINOV2_S = "vit_small_patch14_dinov2.lvd142m"
MOBILENETV3_ENCODER = "tu-mobilenetv3_large_100"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_GRAY_WEIGHTS = (0.299, 0.587, 0.114)  # ITU-R BT.601, as cv2.COLOR_RGB2GRAY

Arch = Literal["dinov2_s", "mnv3_unet"]


class DetModelConfig(StrictModel):
    """Detector architecture. Fields of the other architecture are ignored."""

    arch: Arch = "dinov2_s"
    input_size: int = 518
    pretrained: bool = True  # download ImageNet / DINOv2 weights (timm, Hugging Face hub)
    # DINOv2-S head (NOT IN PAPER)
    backbone_layers: int = 4  # last n transformer blocks feeding the head
    head_channels: tuple[int, int, int] = (256, 128, 64)
    # MobileNetV3 U-Net decoder (NOT IN PAPER)
    decoder_channels: tuple[int, int, int, int, int] = (128, 64, 32, 16, 16)

    @model_validator(mode="after")
    def _check_size(self) -> "DetModelConfig":
        stride = 14 if self.arch == "dinov2_s" else 32
        if self.input_size % stride:
            raise ValueError(f"{self.arch} needs an input size divisible by {stride}")
        return self


class _Normalize(nn.Module):
    """``[0, 255]`` RGB -> ImageNet-normalised RGB, or normalised gray (``gray=True``)."""

    gray_weights: torch.Tensor | None
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, gray: bool) -> None:
        super().__init__()
        mean, std = torch.tensor(_IMAGENET_MEAN), torch.tensor(_IMAGENET_STD)
        if gray:
            weights = torch.tensor(_GRAY_WEIGHTS)
            mean, std = (mean * weights).sum()[None], (std * weights).sum()[None]
            self.register_buffer("gray_weights", weights.view(1, 3, 1, 1) / 255.0)
        else:
            self.register_buffer("gray_weights", None)
        self.register_buffer("mean", mean.view(1, -1, 1, 1))
        self.register_buffer("std", std.view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise a ``(B, 3, H, W)`` batch."""
        if self.gray_weights is not None:
            x = (x * self.gray_weights).sum(dim=1, keepdim=True)
        else:
            x = x / 255.0
        return (x - self.mean) / self.std


def _conv_bn_relu(cin: int, cout: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Dinov2Segmenter(nn.Module):
    """Frozen DINOv2 ViT-S/14 + trained convolutional mask head."""

    backbone: Any  # timm VisionTransformer (untyped)

    def __init__(self, config: DetModelConfig) -> None:
        super().__init__()
        import timm

        self.layers = config.backbone_layers
        self.normalize = _Normalize(gray=False)
        self.backbone = timm.create_model(
            DINOV2_S, pretrained=config.pretrained, num_classes=0, img_size=config.input_size
        )
        self.backbone.requires_grad_(False)
        c1, c2, c3 = config.head_channels
        width = self.layers * int(self.backbone.embed_dim)
        self.head = nn.Sequential(
            _conv_bn_relu(width, c1, 1),
            _conv_bn_relu(c1, c1, 3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv_bn_relu(c1, c2, 3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv_bn_relu(c2, c3, 3),
            nn.Conv2d(c3, 1, 1),
        )

    def train(self, mode: bool = True) -> "Dinov2Segmenter":
        """Set the head's mode; the frozen backbone always stays in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` RGB in ``[0, 255]`` -> ``(B, 1, S, S)`` logits."""
        size = x.shape[-2:]
        with torch.no_grad():
            features = self.backbone.forward_intermediates(
                self.normalize(x),
                indices=self.layers,
                norm=True,
                output_fmt="NCHW",
                intermediates_only=True,
            )
        logits = self.head(torch.cat(features, dim=1))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class MobileUnetSegmenter(nn.Module):
    """U-Net with a MobileNetV3-Large encoder on gray input."""

    def __init__(self, config: DetModelConfig) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        self.normalize = _Normalize(gray=True)
        self.unet = smp.Unet(
            encoder_name=MOBILENETV3_ENCODER,
            encoder_weights="imagenet" if config.pretrained else None,
            in_channels=1,
            classes=1,
            decoder_channels=config.decoder_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` RGB in ``[0, 255]`` -> ``(B, 1, S, S)`` logits."""
        return self.unet(self.normalize(x))


def build_detector(config: DetModelConfig) -> nn.Module:
    """Instantiate the configured detector candidate."""
    if config.arch == "dinov2_s":
        return Dinov2Segmenter(config)
    return MobileUnetSegmenter(config)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
