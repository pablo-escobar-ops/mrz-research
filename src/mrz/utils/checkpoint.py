"""Atomic, resumable checkpoints (survive Colab disconnects mid-write)."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mrz.utils.logging import get_logger

logger = get_logger(__name__)


def capture_rng_state() -> dict[str, Any]:
    """Snapshot of all RNG states needed to resume training bit-for-bit (where possible)."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states captured by ``capture_rng_state``.

    The states must be CPU byte tensors, but a checkpoint loaded with
    ``map_location="cuda"`` moves every tensor to the GPU, so they are moved back first.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Save ``state`` atomically: write to a temp file in the same directory, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    logger.debug("saved checkpoint %s", path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint saved by ``save_checkpoint``.

    ``weights_only=False`` is required because checkpoints hold RNG and optimizer state; only
    load checkpoints produced by this project.
    """
    state: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=False)
    return state
