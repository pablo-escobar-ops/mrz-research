"""Pack a directory into one tar and back (Drive is fast for one big file, slow for many small).

Archives are uncompressed: their content (JPEG images) is already compressed.
"""

import tarfile
from pathlib import Path

from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

# tarfile extraction filters exist from 3.10.12 / 3.11.4 on; our own archives are trusted anyway.
_EXTRACT_KWARGS: dict[str, str] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}


def pack_directory(source: Path, target: Path) -> Path:
    """Write ``source`` (recursively) to the tar ``target``, atomically.

    Members are stored under ``source.name/`` so that ``unpack(target, source.parent)``
    recreates ``source``.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    files = sorted(p for p in source.rglob("*") if p.is_file())
    with tarfile.open(tmp, "w") as tar:
        for path in track(files, f"pack {source.name}", unit="file"):
            tar.add(path, arcname=(Path(source.name) / path.relative_to(source)).as_posix())
    tmp.replace(target)
    logger.info("packed %s -> %s (%.2f GB)", source, target, target.stat().st_size / 1e9)
    return target


def unpack(archive: Path, destination: Path) -> None:
    """Extract a ``pack_directory`` tar into ``destination``."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in track(tar, f"unpack {archive.name}", unit="file"):
            tar.extract(member, destination, **_EXTRACT_KWARGS)  # type: ignore[arg-type]
    logger.info("unpacked %s -> %s", archive, destination)
