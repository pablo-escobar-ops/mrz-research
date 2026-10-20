"""Torch device selection."""

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

DeviceName = Literal["auto", "cuda", "mps", "cpu"]


def get_device(prefer: DeviceName = "auto") -> "torch.device":
    """Return the requested device, or the best available one for ``"auto"``.

    Raises:
        RuntimeError: if an explicitly requested accelerator is unavailable.
    """
    import torch

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if prefer == "auto":
        name = next(candidate for candidate in ("cuda", "mps", "cpu") if available[candidate])
    elif available[prefer]:
        name = prefer
    else:
        raise RuntimeError(f"requested device '{prefer}' is not available")
    return torch.device(name)
