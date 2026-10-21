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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rng_state_restores_from_a_checkpoint_loaded_onto_the_gpu(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"rng": capture_rng_state()})
    first = torch.rand(1).item()
    state = load_checkpoint(path, map_location="cuda")  # moves the RNG byte tensors to the GPU
    restore_rng_state(state["rng"])
    assert torch.rand(1).item() == first
