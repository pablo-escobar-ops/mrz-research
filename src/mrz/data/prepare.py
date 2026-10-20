"""Dataset preparation entry points, called from ``notebooks/01_prepare_data.ipynb``.

Flow per dataset: ``download`` (to fast VM disk) -> ``build_manifest`` (validated JSONL +
summary, written to persistent storage) -> optionally ``archive_raw`` (one tar on Drive, so a
new VM session can ``restore_raw`` instead of re-downloading).
"""

import tarfile
from pathlib import Path
from types import ModuleType
from typing import Literal

from mrz.data import manifest as mf
from mrz.data.datasets import midv500, midv2020, midvlait
from mrz.data.schema import ManifestRecord
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

DatasetName = Literal["midv500", "midv2020", "midvlait"]
_MODULES: dict[str, ModuleType] = {"midv500": midv500, "midv2020": midv2020, "midvlait": midvlait}


class PrepareConfig(StrictModel):
    """Settings for ``configs/data/prepare.yaml``."""

    datasets: tuple[DatasetName, ...] = ("midvlait", "midv500", "midv2020")
    train_datasets: tuple[DatasetName, ...] = ("midv2020",)
    val_fraction: float = 0.15  # NOT IN PAPER: share of MIDV-2020 documents held out
    split_seed: int = 0
    midv2020_parts: tuple[str, ...] = midv2020.PARTS


def download(name: DatasetName, raw_root: Path, config: PrepareConfig | None = None) -> Path:
    """Download one dataset into ``raw_root/<name>`` (idempotent, resumable)."""
    config = config or PrepareConfig()
    if name == "midv2020":
        return midv2020.download(raw_root, parts=config.midv2020_parts)
    module = _MODULES[name]
    result: Path = module.download(raw_root)
    return result


def build_manifest(
    name: DatasetName, raw_root: Path, manifests_root: Path, config: PrepareConfig | None = None
) -> list[ManifestRecord]:
    """Build, split, leakage-check and write ``<manifests_root>/<name>.jsonl`` (+ summary)."""
    config = config or PrepareConfig()
    records = list(_MODULES[name].build_records(raw_root))
    if not records:
        raise RuntimeError(f"no records for {name} under {raw_root}; download it first")
    if name in config.train_datasets:
        records = mf.assign_splits(records, config.val_fraction, config.split_seed)
    else:
        records = mf.with_split(records, "test")
    mf.check_no_leakage(records)
    path = manifests_root / f"{name}.jsonl"
    mf.write_manifest(records, path)
    mf.dump_summary(records, manifests_root / f"{name}.summary.json")
    logger.info("%s: %s", name, mf.summarize(records))
    return records


def archive_raw(name: DatasetName, raw_root: Path, archive_dir: Path) -> Path:
    """Pack ``raw_root/<name>`` into one uncompressed tar (images are already compressed).

    Writing one large file to Google Drive is much faster than many small ones.
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / f"{name}.tar"
    tmp = target.with_suffix(".tar.tmp")
    with tarfile.open(tmp, "w") as tar:
        tar.add(raw_root / name, arcname=name)
    tmp.replace(target)
    logger.info("archived %s -> %s (%.2f GB)", name, target, target.stat().st_size / 1e9)
    return target


def restore_raw(name: DatasetName, raw_root: Path, archive_dir: Path) -> Path:
    """Unpack an ``archive_raw`` tar into ``raw_root`` unless the dataset is already there."""
    destination = raw_root / name
    if destination.is_dir() and any(destination.iterdir()):
        logger.info("%s already present at %s", name, destination)
        return destination
    with tarfile.open(archive_dir / f"{name}.tar") as tar:
        tar.extractall(raw_root, filter="data")
    logger.info("restored %s from %s", name, archive_dir)
    return destination
