"""Manifest IO, task views, document-level splits and leakage checks."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from mrz.data.schema import ManifestRecord, Split
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

RecordFilter = Callable[[ManifestRecord], bool]


class Framed(Protocol):
    """Anything carrying capture metadata: manifest records and the rows of derived caches."""

    @property
    def capture(self) -> str: ...  # noqa: D102
    @property
    def sequence(self) -> str | None: ...  # noqa: D102
    @property
    def frame(self) -> int | None: ...  # noqa: D102


FramedT = TypeVar("FramedT", bound=Framed)


def write_manifest(records: Iterable[ManifestRecord], path: Path) -> int:
    """Write records as JSON Lines (atomically). Returns the number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(record.model_dump_json() + "\n")
            count += 1
    tmp.replace(path)
    logger.info("wrote %d records to %s", count, path)
    return count


def read_manifest(path: Path) -> list[ManifestRecord]:
    """Read and validate a JSON Lines manifest."""
    with path.open(encoding="utf-8") as fh:
        return [ManifestRecord.model_validate_json(line) for line in fh if line.strip()]


def file_sha256(path: Path) -> str:
    """Content hash of a file (recorded in run dirs to pin the exact manifest used)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- task views (paper, Sec. II-E: task-specific filtering) -------------------------------


def detection_usable(record: ManifestRecord) -> bool:
    """Image usable for detector training/eval: has a well-formed MRZ annotation."""
    return record.flags.format_ok


def e2e_usable(record: ManifestRecord) -> bool:
    """Image usable for end-to-end eval: no MRZ line is cut off by the frame."""
    return record.flags.format_ok and not record.flags.any_line_cut


def select(records: Iterable[ManifestRecord], *filters: RecordFilter) -> list[ManifestRecord]:
    """Records passing every filter."""
    return [r for r in records if all(f(r) for f in filters)]


def in_split(*splits: Split) -> RecordFilter:
    """Filter factory: records in any of ``splits``."""
    return lambda record: record.split in splits


def subsample_clips(items: Sequence[FramedT], stride: int) -> list[FramedT]:
    """Keep every ``stride``-th frame of each video clip, by frame order within the clip.

    Near-duplicate sub-sampling (NOT IN PAPER). Items that are not clip frames are always kept.

    Raises:
        ValueError: if ``stride < 1``.
    """
    if stride < 1:
        raise ValueError("clip_frame_stride must be >= 1")
    if stride == 1:
        return list(items)
    frames: dict[str, list[int]] = {}
    for item in items:
        if item.capture == "clip" and item.sequence is not None and item.frame is not None:
            frames.setdefault(item.sequence, []).append(item.frame)
    keep = {seq: set(sorted(set(fs))[::stride]) for seq, fs in frames.items()}
    return [
        item
        for item in items
        if item.capture != "clip"
        or item.sequence is None
        or item.frame is None
        or item.frame in keep[item.sequence]
    ]


# --- splits ---------------------------------------------------------------------------------


def assign_splits(
    records: Sequence[ManifestRecord], val_fraction: float, seed: int
) -> list[ManifestRecord]:
    """Assign train/val by *document identity* (never by frame).

    Documents are ordered by a seeded hash of their id and the first ``round(n * val_fraction)``
    go to validation, so the assignment is deterministic and independent of record order.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    doc_ids = sorted({r.doc_id for r in records})
    ranked = sorted(doc_ids, key=lambda d: hashlib.sha256(f"{seed}:{d}".encode()).hexdigest())
    val_docs = set(ranked[: round(len(ranked) * val_fraction)])
    return [
        r.model_copy(update={"split": "val" if r.doc_id in val_docs else "train"}) for r in records
    ]


def with_split(records: Sequence[ManifestRecord], split: Split) -> list[ManifestRecord]:
    """Assign the same split to every record (e.g. whole test datasets)."""
    return [r.model_copy(update={"split": split}) for r in records]


def check_no_leakage(records: Iterable[ManifestRecord]) -> None:
    """Raise if any document identity appears in more than one split.

    Raises:
        ValueError: listing up to five leaking document ids.
    """
    splits_by_doc: dict[str, set[str]] = {}
    for record in records:
        splits_by_doc.setdefault(record.doc_id, set()).add(record.split)
    leaking = sorted(doc for doc, splits in splits_by_doc.items() if len(splits) > 1)
    if leaking:
        raise ValueError(f"{len(leaking)} documents span several splits, e.g. {leaking[:5]}")


def summarize(records: Sequence[ManifestRecord]) -> dict[str, object]:
    """Counts for the data card: images, documents, formats, captures and flag totals."""
    return {
        "images": len(records),
        "documents": len({r.doc_id for r in records}),
        "by_split": dict(Counter(r.split for r in records)),
        "by_format": dict(Counter(r.mrz_format for r in records)),
        "by_capture": dict(Counter(r.capture for r in records)),
        "by_doc_type": dict(sorted(Counter(r.doc_type for r in records).items())),
        "e2e_usable": sum(e2e_usable(r) for r in records),
        "lines_cut_off": sum(line.cut_off for r in records for line in r.lines),
        "doc_fully_visible": sum(r.flags.doc_fully_visible for r in records),
        "checks_ok": sum(r.flags.checks_ok for r in records),
    }


def dump_summary(records: Sequence[ManifestRecord], path: Path) -> None:
    """Write ``summarize`` output next to a manifest."""
    path.write_text(json.dumps(summarize(records), indent=2), encoding="utf-8")
