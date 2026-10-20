import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mrz.utils.checkpoint import (  # noqa: E402
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)


def test_save_load_roundtrip_is_atomic(tmp_path: Path) -> None:
    path = tmp_path / "ckpt" / "last.pt"
    save_checkpoint(path, {"step": 3, "w": torch.ones(2)})
    assert not path.with_suffix(".pt.tmp").exists()
    state = load_checkpoint(path)
    assert state["step"] == 3
    assert torch.equal(state["w"], torch.ones(2))


def test_rng_state_restores_streams() -> None:
    state = capture_rng_state()
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    restore_rng_state(state)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == first
