"""Visual QA of detector samples and predictions (tiles for notebooks; public data only).

Colors (BGR): target mask green, predicted mask red, overlap yellow.
"""

import random
from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt
import torch

from mrz.data.qa import tile
from mrz.detect.data import DetDataset

Image = npt.NDArray[np.uint8]


def overlay(
    image_rgb: Image,
    target: npt.NDArray[np.integer] | None = None,
    pred: npt.NDArray[np.bool_] | None = None,
    alpha: float = 0.45,
) -> Image:
    """BGR copy of ``image_rgb`` with the target (green) and/or prediction (red) blended in."""
    out = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    color = np.zeros_like(out)
    if target is not None:
        color[target > 0, 1] = 255
    if pred is not None:
        color[pred, 2] = 255
    covered = color.any(axis=2)
    out[covered] = (1 - alpha) * out[covered] + alpha * color[covered]
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_grid(dataset: DetDataset, n: int = 12, seed: int = 0, cols: int = 4) -> Image:
    """Tile ``n`` random items of ``dataset`` (augmented if it augments) with their targets."""
    indices = random.Random(seed).sample(range(len(dataset)), min(n, len(dataset)))
    return tile([overlay(*dataset.load(i)) for i in indices], cols=cols)


@torch.no_grad()
def prediction_grid(
    model: torch.nn.Module,
    dataset: DetDataset,
    indices: Sequence[int],
    threshold: float = 0.5,
    cols: int = 4,
) -> Image:
    """Tile model inputs with target (green) and thresholded prediction (red) for ``indices``."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tiles = []
    for i in indices:
        image, mask = dataset.load(i)
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None].float()
        prob = model(x.to(device)).sigmoid()[0, 0].cpu().numpy()
        tiles.append(overlay(image, mask, prob >= threshold))
    model.train(was_training)
    return tile(tiles, cols=cols)
