"""Torch dataset over a detector cache.

Each item is ``(image, mask, index)``: ``image`` is a ``(3, S, S)`` uint8 RGB tensor (the
letterboxed or augmented input, raw ``[0, 255]``), ``mask`` a ``(1, S, S)`` uint8 tensor with
values 0/1 and ``index`` the position in ``samples``. The default collate function batches them;
images stay uint8 until they reach the GPU.

Evaluation items use ``mrz.detect.preprocess.letterbox`` exactly as inference does. Their mask is
the letterboxed target, used for the loss only: metrics are computed at cache resolution
(``mrz.detect.evaluate``).
"""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

from mrz.data.imageio import read_bgr
from mrz.detect.augment import DetAugConfig, augment_sample
from mrz.detect.cache import DetSample
from mrz.detect.preprocess import letterbox
from mrz.geometry.quads import as_quad, project, rasterize
from mrz.utils.training import worker_rng

Item = tuple[torch.Tensor, torch.Tensor, int]


def read_rgb(path: Path) -> npt.NDArray[np.uint8]:
    """Read an image file as ``(H, W, 3)`` uint8 RGB."""
    return np.asarray(cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2RGB), dtype=np.uint8)


def gt_mask(sample: DetSample) -> npt.NDArray[np.bool_]:
    """Ground-truth MRZ mask at cache resolution, ``(height, width)`` bool."""
    return rasterize([as_quad(sample.mrz_quad)], sample.width, sample.height) > 0


class DetDataset(Dataset[Item]):
    """Cached detector images, augmented (training) or letterboxed (evaluation)."""

    def __init__(
        self,
        samples: Sequence[DetSample],
        cache_dirs: dict[str, Path],
        size: int,
        augment: DetAugConfig | None = None,
    ) -> None:
        """Create the dataset.

        Args:
            samples: Index rows to serve.
            cache_dirs: Cache directory per dataset name (``DetSample.dataset``).
            size: Side of the square model input.
            augment: Training augmentation; None for deterministic evaluation inputs.
        """
        self.samples = list(samples)
        self.cache_dirs = cache_dirs
        self.size = size
        self.augment = augment
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def load(self, index: int) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """``(S, S, 3)`` uint8 RGB input and ``(S, S)`` uint8 0/1 mask for ``index``."""
        sample = self.samples[index]
        image = read_rgb(self.cache_dirs[sample.dataset] / sample.path)
        quad = as_quad(sample.mrz_quad)
        if self.augment is not None:
            if self._rng is None:
                self._rng = worker_rng()
            return augment_sample(image, quad, self.size, self.augment, self._rng)
        boxed, box = letterbox(image, self.size)
        target = rasterize([project(quad, box.matrix())], self.size, self.size)
        canvas = np.zeros_like(target)
        canvas[
            box.offset_y : box.offset_y + box.height, box.offset_x : box.offset_x + box.width
        ] = 1
        return boxed, ((target > 0) & (canvas > 0)).astype(np.uint8)

    def __getitem__(self, index: int) -> Item:
        image, mask = self.load(index)
        chw = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return chw, torch.from_numpy(mask[None]), index
