"""Download the OpenOCR SVTRv2 pretrained checkpoints (English, Union14M-L-Filter).

The checkpoints are Google Drive folders linked from
``Topdu/OpenOCR/configs/rec/svtrv2/readme.md`` (Apache-2.0). Each holds ``best.pth``,
``config.yml`` and the training log. They are fetched with ``gdown`` (preinstalled on Colab)
and cached, e.g. on Drive under ``mrz/weights/openocr``.
"""

from pathlib import Path

from mrz.ocr.model import Variant
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

DRIVE_FOLDERS: dict[str, str] = {
    "tiny": "12ZUGkCS7tEhFhWa2RKKtyB0tPjhH4d9s",
    "small": "1mOG3EUAOsmD16B-VIelVDYf_O64q0G3M",
    "base": "11u11ptDzQ4BF9RRsOYdZnXl6ell2h4jN",
}
_MIN_CHECKPOINT_BYTES = 1_000_000


def ensure_openocr_checkpoint(variant: Variant, cache_dir: Path) -> Path:
    """Path to ``<cache_dir>/svtrv2_<variant>/best.pth``, downloading it first if needed.

    Raises:
        RuntimeError: if the download does not produce a plausible checkpoint.
    """
    target_dir = cache_dir / f"svtrv2_{variant}"
    checkpoint = target_dir / "best.pth"
    if checkpoint.is_file() and checkpoint.stat().st_size > _MIN_CHECKPOINT_BYTES:
        return checkpoint
    import gdown  # optional dependency, only needed for this one-off download

    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("downloading OpenOCR SVTRv2-%s weights to %s", variant, target_dir)
    gdown.download_folder(id=DRIVE_FOLDERS[variant], output=str(target_dir), quiet=False)
    if not checkpoint.is_file() or checkpoint.stat().st_size <= _MIN_CHECKPOINT_BYTES:
        raise RuntimeError(f"download of SVTRv2-{variant} did not produce {checkpoint}")
    return checkpoint
