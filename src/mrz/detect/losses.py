"""Detector loss (paper, Sec. II-B: BCE + Dice with an increased foreground weight).

The MRZ block covers a few percent of the input, so plain BCE favours background. The paper
raises the foreground weight without giving its value: ``pos_weight`` is NOT IN PAPER, as is the
Dice weight and smoothing.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from mrz.utils.config import StrictModel


class LossConfig(StrictModel):
    """BCE + Dice weights (NOT IN PAPER)."""

    pos_weight: float = 3.0  # BCE weight of foreground pixels
    dice_weight: float = 1.0
    smooth: float = 1.0  # Dice smoothing; an empty target with an empty prediction costs 0


class BceDiceLoss(nn.Module):
    """``BCE(pos_weight) + dice_weight * (1 - soft Dice)``, Dice computed per image."""

    pos_weight: torch.Tensor

    def __init__(self, config: LossConfig | None = None) -> None:
        super().__init__()
        self.config = config or LossConfig()
        self.register_buffer("pos_weight", torch.tensor(self.config.pos_weight))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean loss of ``(B, 1, H, W)`` logits against a 0/1 target of the same shape."""
        logits, target = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        prob = logits.sigmoid().flatten(1)
        flat = target.flatten(1)
        smooth = self.config.smooth
        dice = (2 * (prob * flat).sum(1) + smooth) / (prob.sum(1) + flat.sum(1) + smooth)
        return bce + self.config.dice_weight * (1 - dice).mean()
