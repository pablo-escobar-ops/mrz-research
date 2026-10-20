"""MRZ recognizer: SVTRv2 encoder + RCTC head over the 38-class MRZ alphabet (37 + CTC blank).

``load_pretrained`` initialises from an OpenOCR checkpoint: the encoder and the head's attention
pooling are copied as-is. The classifier rows for the 37 MRZ characters are copied from the
pretrained English classifier (all of them exist there), and so is the blank row. Paper,
Sec. II-C re-initialises the head; copying the matching rows is NOT IN PAPER but gives the
same label space with a warm start.
"""

from pathlib import Path
from typing import Literal

import torch
from torch import nn

from mrz.ocr.codec import CtcCodec
from mrz.ocr.svtrv2 import RCTCDecoder, SVTRv2Encoder
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

Variant = Literal["tiny", "small", "base"]

# OpenOCR configs/rec/svtrv2/svtrv2_{tiny,small,}_rctc.yml (encoder section).
_STAGE_MIXERS = (
    ("Conv",) * 3,
    ("Conv", "Conv", "Conv", "FGlobal", "Global", "Global"),
    ("Global",) * 3,
)
_VARIANTS: dict[str, dict[str, object]] = {
    "tiny": {"dims": (64, 128, 256), "depths": (3, 6, 3), "num_heads": (2, 4, 8)},
    "small": {"dims": (96, 192, 384), "depths": (3, 6, 3), "num_heads": (3, 6, 12)},
    "base": {
        "dims": (128, 256, 384),
        "depths": (6, 6, 6),
        "num_heads": (4, 8, 12),
        "mixer": (
            ("Conv",) * 6,
            ("Conv", "Conv", "FGlobal", "Global", "Global", "Global"),
            ("Global",) * 6,
        ),
    },
}
_SUB_K = ((1, 1), (2, 1), (1, 1))

# OpenOCR tools/utils/EN_symbol_dict.txt (94 symbols); the CTC blank is class 0.
OPENOCR_EN_SYMBOLS = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


class OcrModelConfig(StrictModel):
    """Architecture settings (``model:`` section of ``configs/ocr/*.yaml``)."""

    variant: Variant = "tiny"
    drop_path_rate: float = 0.1  # OpenOCR default


class MrzRecognizer(nn.Module):
    """SVTRv2 + RCTC. ``forward`` maps ``(B, 3, 48, 1024)`` to ``(B, 256, 38)`` logits."""

    def __init__(self, config: OcrModelConfig, num_classes: int) -> None:
        super().__init__()
        spec = dict(_VARIANTS[config.variant])
        mixer = spec.pop("mixer", _STAGE_MIXERS)
        self.encoder = SVTRv2Encoder(
            mixer=mixer,  # type: ignore[arg-type]
            sub_k=_SUB_K,
            drop_path_rate=config.drop_path_rate,
            **spec,  # type: ignore[arg-type]
        )
        self.decoder = RCTCDecoder(self.encoder.out_channels, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Per-time-step class logits ``(B, T, C)``."""
        return self.decoder(self.encoder(images))


def build_model(config: OcrModelConfig, codec: CtcCodec | None = None) -> MrzRecognizer:
    """Randomly initialised recognizer for ``codec``'s alphabet (default: MRZ)."""
    codec = codec or CtcCodec()
    model = MrzRecognizer(config, codec.num_classes)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("SVTRv2-%s recognizer: %.2fM parameters", config.variant, n_params / 1e6)
    return model


def load_pretrained(
    model: MrzRecognizer,
    checkpoint: Path,
    codec: CtcCodec | None = None,
    source_symbols: str = OPENOCR_EN_SYMBOLS,
) -> None:
    """Initialise ``model`` from an OpenOCR SVTRv2 checkpoint (``best.pth``).

    Raises:
        RuntimeError: if an encoder or head weight is missing or has the wrong shape.
    """
    codec = codec or CtcCodec()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    prefix_map = {"encoder.": "encoder.", "decoder.ctc_decoder.": "decoder."}
    mapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for src, dst in prefix_map.items():
            if key.startswith(src):
                mapped[dst + key[len(src) :]] = value

    # Classifier: gather the pretrained rows of our classes (blank stays at index 0).
    src_index = {ch: i + 1 for i, ch in enumerate(source_symbols)}
    missing = [ch for ch in codec.alphabet if ch not in src_index]
    if missing:
        raise RuntimeError(f"pretrained dictionary lacks characters {missing}")
    rows = torch.tensor([0] + [src_index[ch] for ch in codec.alphabet])
    for name in ("decoder.fc.weight", "decoder.fc.bias"):
        mapped[name] = mapped[name][rows]

    own = model.state_dict()
    problems = [k for k in own if k not in mapped or mapped[k].shape != own[k].shape]
    if problems:
        raise RuntimeError(f"checkpoint does not fit the model: {problems[:5]} ...")
    model.load_state_dict({k: mapped[k] for k in own})
    logger.info("loaded pretrained weights from %s", checkpoint)
