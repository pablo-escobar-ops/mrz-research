"""Torch datasets for OCR training: Syn-MRZ (infinite stream) and cached real line crops.

Each sample is ``(image, text)`` with ``image`` a ``(3, 48, 1024)`` float tensor from
``mrz.ocr.preprocess.to_input``. ``collate`` builds the CTC targets.

Randomness: every DataLoader worker derives its NumPy generator from the worker seed that
PyTorch assigns (``base_seed + worker_id``; ``base_seed`` is drawn from the seeded main-process
RNG each epoch), so augmentation is reproducible for a given seed and differs across workers
and epochs.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from mrz.ocr.augment import CropAugConfig, WindowConfig, augment_crop, crop_window
from mrz.ocr.codec import CtcCodec
from mrz.ocr.crops import LineCrop
from mrz.ocr.preprocess import DEFAULT_SPEC, OcrInputSpec, to_input
from mrz.synth.generator import SynthConfig, SyntheticLineGenerator

Sample = tuple[torch.Tensor, str]


def _worker_rng() -> np.random.Generator:
    info = get_worker_info()
    seed = info.seed if info is not None else torch.initial_seed()
    return np.random.default_rng(seed % 2**63)


def read_rgb(path: Path) -> npt.NDArray[np.uint8]:
    """Read an image file as an RGB uint8 array.

    Raises:
        FileNotFoundError: if the file is missing or cannot be decoded.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)


class CropDataset(Dataset[Sample]):
    """Cached real line crops, augmented (training) or with a fixed window (evaluation)."""

    def __init__(
        self,
        crops: Sequence[LineCrop],
        cache_dirs: dict[str, Path],
        augment: CropAugConfig | None = None,
        eval_window: WindowConfig | None = None,
        spec: OcrInputSpec = DEFAULT_SPEC,
    ) -> None:
        """Create the dataset.

        Args:
            crops: Index rows to serve.
            cache_dirs: Cache directory per dataset name (``LineCrop.dataset``).
            augment: Training augmentation; None for deterministic evaluation crops.
            eval_window: Window used when ``augment`` is None (default ``WindowConfig()``).
            spec: OCR input geometry.
        """
        self.crops = list(crops)
        self.cache_dirs = cache_dirs
        self.augment = augment
        self.eval_window = eval_window or WindowConfig()
        self.spec = spec
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.crops)

    def load(self, index: int) -> npt.NDArray[np.uint8]:
        """The (augmented or fixed-window) RGB crop for ``index``, before preprocessing."""
        crop = self.crops[index]
        image = read_rgb(self.cache_dirs[crop.dataset] / crop.path)
        if self.augment is None:
            return crop_window(image, crop.inner_box, self.eval_window)
        if self._rng is None:
            self._rng = _worker_rng()
        return augment_crop(image, crop.inner_box, self.augment, self._rng)

    def __getitem__(self, index: int) -> Sample:
        return torch.from_numpy(to_input(self.load(index), self.spec)), self.crops[index].text


class SynthDataset(IterableDataset[Sample]):
    """Endless Syn-MRZ line stream; each worker runs its own seeded generator."""

    def __init__(
        self, font_paths: list[Path], config: SynthConfig, spec: OcrInputSpec = DEFAULT_SPEC
    ) -> None:
        self.font_paths = font_paths
        self.config = config
        self.spec = spec

    def __iter__(self) -> Iterator[Sample]:
        seed = int(_worker_rng().integers(2**62))
        for image, text in SyntheticLineGenerator(self.font_paths, self.config, seed):
            yield torch.from_numpy(to_input(image, self.spec)), text


@dataclass(frozen=True, slots=True)
class Batch:
    """A collated OCR batch.

    Attributes:
        images: ``(B, 3, H, W)`` float32.
        targets: Concatenated label indices ``(sum(lengths),)`` int64.
        target_lengths: ``(B,)`` int64.
        texts: Ground-truth strings.
    """

    images: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    texts: tuple[str, ...]


class Collate:
    """Batch samples and encode their texts for CTC (picklable for DataLoader workers)."""

    def __init__(self, codec: CtcCodec) -> None:
        self.codec = codec

    def __call__(self, samples: Sequence[Sample]) -> Batch:
        """Stack images and concatenate the encoded texts."""
        images, texts = zip(*samples, strict=True)
        encoded = [self.codec.encode(t) for t in texts]
        return Batch(
            images=torch.stack(images),
            targets=torch.tensor([i for e in encoded for i in e], dtype=torch.long),
            target_lengths=torch.tensor([len(e) for e in encoded], dtype=torch.long),
            texts=tuple(texts),
        )
