"""Small training-loop helpers shared by the OCR and detector trainers (torch only).

Randomness in DataLoader workers: every worker derives its NumPy generator from the worker seed
that PyTorch assigns (``base_seed + worker_id``; ``base_seed`` is drawn from the seeded
main-process RNG each epoch), so augmentation is reproducible for a given seed and differs
across workers and epochs.
"""

from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import get_worker_info

T = TypeVar("T")


def worker_init(_worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: run OpenCV single-threaded inside each worker.

    Colab has 2 vCPUs; without this every worker starts its own OpenCV thread pool
    (oversubscription).
    """
    cv2.setNumThreads(0)


def worker_rng() -> np.random.Generator:
    """NumPy generator seeded from the current DataLoader worker (or the main process)."""
    info = get_worker_info()
    seed = info.seed if info is not None else torch.initial_seed()
    return np.random.default_rng(seed % 2**63)


def infinite(loader: Iterable[T]) -> Iterator[T]:
    """Cycle through ``loader`` forever (a new epoch, and shuffle, on every pass)."""
    while True:
        yield from loader


def param_groups(
    model: nn.Module, weight_decay: float, no_decay_suffixes: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """AdamW groups without weight decay on biases, norms and the named parameters.

    Frozen parameters (``requires_grad=False``) are left out.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        skip = param.ndim <= 1 or name.endswith(no_decay_suffixes)
        (no_decay if skip else decay).append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
