"""Intake of the company dataset: one CSV row per image, validated, split by document.

Input contract (``templates/private_dataset_template.csv``):

| column | required | meaning |
|---|---|---|
| ``image_path`` | yes | image file, relative to the images root |
| ``doc_id`` | yes | identity of the physical document (same document, several photos -> same id) |
| ``mrz_line1``, ``mrz_line2`` | yes | ground-truth MRZ lines, exactly as printed (``<`` fillers) |
| ``mrz_line3`` | TD1 only | third line of ID cards |
| ``capture`` | no | ``photo`` (default), ``scan_upright``, ``scan_rotated``, ``frame`` |
| ``mrz_quad`` | no | MRZ block corners ``x1 y1 ... x4 y4`` (TL, TR, BR, BL; see below) |
| ``split`` | no | ``train`` / ``val`` / ``test`` per document (``mrz.private.collect`` writes it) |

``mrz_quad`` is in pixels of the image as displayed (EXIF orientation applied), around all MRZ
lines. It enables detector fine-tuning; without it, lines are located by the baseline models.

Reviews made with the annotation tool (``mrz.private.annotations``: MRZ corners, corrected MRZ
text, exclusions) are overlaid on the CSV rows before validation, if a review file is given.

Rows that fail validation are excluded and **counted** (never printed with their content).
Splits are by document (paper, Exp 3: 70/15/15): the ``split`` column if the CSV has one,
otherwise ``document_split`` (a seeded hash of the document id, so a document keeps its split
when more data is added). The fine-tuning subset is a seeded share of
the *training documents*; the remaining training documents are marked ``unassigned`` and not
used. Identifiers written anywhere are hashes: company file names and document ids can
themselves be personal data.
"""

import csv
import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import Field, model_validator

from mrz.core.alphabet import is_mrz_text
from mrz.core.errors import MrzFormatError
from mrz.core.formats import infer_format
from mrz.core.parse import parse_mrz
from mrz.data.imageio import image_size
from mrz.data.schema import Capture, QuadT, Split
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

REQUIRED_COLUMNS = ("image_path", "doc_id", "mrz_line1", "mrz_line2")
OPTIONAL_COLUMNS = ("mrz_line3", "capture", "mrz_quad", "split")
_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})
_CAPTURES: frozenset[str] = frozenset({"photo", "scan_upright", "scan_rotated", "frame"})


class IntakeConfig(StrictModel):
    """Split and subset settings (``configs/private/onprem.yaml``: ``intake``)."""

    train_fraction: float = Field(0.70, gt=0, lt=1)  # paper Exp 3: 70/15/15 by document
    val_fraction: float = Field(0.15, gt=0, lt=1)
    split_seed: int = 0
    finetune_subset: float = Field(1.0, gt=0, le=1)  # share of training documents used
    subset_seed: int = 0
    default_capture: Capture = "photo"

    @model_validator(mode="after")
    def _check_fractions(self) -> "IntakeConfig":
        if self.train_fraction + self.val_fraction >= 1:
            raise ValueError("train_fraction + val_fraction must leave a test share")
        return self


class PrivateSample(StrictModel):
    """One validated image of the company dataset (on-prem file only: contains MRZ text)."""

    sample_id: str  # hash of the image path
    image_path: str  # relative to the images root
    image_width: int
    image_height: int
    doc_key: str  # hash of the company document id
    texts: tuple[str, ...]
    mrz_format: str
    checks_ok: bool
    capture: Capture
    mrz_quad: QuadT | None = None
    split: Split = "unassigned"


def stable_hash(value: str, salt: str = "") -> str:
    """Short, stable, non-reversible-in-practice identifier (first 16 hex digits of SHA-256)."""
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]


def _parse_quad(text: str) -> QuadT:
    values = [float(v) for v in text.replace(",", " ").split()]
    if len(values) != 8:
        raise ValueError("mrz_quad needs 8 numbers")
    pts = [(values[i], values[i + 1]) for i in range(0, 8, 2)]
    return (pts[0], pts[1], pts[2], pts[3])


@dataclass(frozen=True, slots=True)
class IntakeResult:
    """Validated samples and an aggregate report (no MRZ text, no identifiers)."""

    samples: list[PrivateSample]
    report: dict[str, Any]


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    """CSV rows as dicts (UTF-8, header required).

    Raises:
        ValueError: if a required column is missing.
    """
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path.name} lacks required columns {missing}")
        return [dict(row) for row in reader]


def validate_row(row: dict[str, str], images_root: Path, default_capture: Capture) -> PrivateSample:
    """One CSV row -> sample.

    Raises:
        ValueError: with a short, content-free reason (used as an aggregate category).
    """
    rel = (row.get("image_path") or "").strip()
    doc_id = (row.get("doc_id") or "").strip()
    if not rel or not doc_id:
        raise ValueError("missing image_path or doc_id")
    texts = tuple(
        t.strip().upper()
        for t in (row.get("mrz_line1"), row.get("mrz_line2"), row.get("mrz_line3"))
        if t and t.strip()
    )
    if not all(is_mrz_text(t) for t in texts):
        raise ValueError("characters outside the MRZ alphabet")
    try:
        fmt = infer_format(texts)
        checks_ok = parse_mrz(texts).is_valid
    except MrzFormatError as exc:
        raise ValueError("line count/length matches no ICAO layout") from exc
    path = images_root / rel
    if not path.is_file():
        raise ValueError("image file not found")
    try:
        width, height = image_size(path)
    except ValueError as exc:
        raise ValueError("image unreadable") from exc
    capture = (row.get("capture") or "").strip() or default_capture
    if capture not in _CAPTURES:
        raise ValueError("unknown capture value")
    quad_text = (row.get("mrz_quad") or "").strip()
    try:
        quad = _parse_quad(quad_text) if quad_text else None
    except ValueError as exc:
        raise ValueError("malformed mrz_quad") from exc
    return PrivateSample(
        sample_id=stable_hash(rel, "image"),
        image_path=rel.replace("\\", "/"),
        image_width=width,
        image_height=height,
        doc_key=stable_hash(doc_id, "doc"),
        texts=texts,
        mrz_format=fmt.value,
        checks_ok=checks_ok,
        capture=capture,
        mrz_quad=quad,
    )


def _ranked(keys: Iterable[str], salt: str) -> list[str]:
    return sorted(set(keys), key=lambda k: hashlib.sha256(f"{salt}:{k}".encode()).hexdigest())


def document_split(doc_id: str, config: IntakeConfig) -> Split:
    """Train / val / test of one document, from a seeded hash of its id alone.

    A document's split never depends on the other documents, so it stays the same when the
    dataset grows (new days of data): a test document can never move into training.
    """
    return _split_of_key(stable_hash(doc_id, "doc"), config)


def _split_of_key(doc_key: str, config: IntakeConfig) -> Split:
    digest = hashlib.sha256(f"split:{config.split_seed}:{doc_key}".encode())
    u = int(digest.hexdigest()[:15], 16) / 16**15  # uniform in [0, 1)
    if u < config.train_fraction:
        return "train"
    return "val" if u < config.train_fraction + config.val_fraction else "test"


def assign_splits(
    samples: Sequence[PrivateSample],
    config: IntakeConfig,
    given: dict[str, Split] | None = None,
) -> list[PrivateSample]:
    """Document-level train/val/test split, then the fine-tuning subset of training documents.

    Args:
        samples: Validated samples.
        config: Fractions, seeds and the fine-tuning subset.
        given: ``doc_key -> split`` from the CSV's ``split`` column, if it has one; otherwise
            ``document_split`` decides (the same rule ``mrz.private.collect`` writes).

    Raises:
        ValueError: if train, val or test would have no document.
    """
    split_of: dict[str, Split] = {}
    for s in samples:
        split_of[s.doc_key] = (given or {}).get(s.doc_key) or _split_of_key(s.doc_key, config)
    counts = Counter(split_of.values())
    if min(counts[k] for k in ("train", "val", "test")) < 1:
        raise ValueError(
            f"too few documents ({len(split_of)}) for a train/val/test split by document: "
            f"{dict(counts)}"
        )
    train_docs = _ranked(
        (d for d, s in split_of.items() if s == "train"), f"subset:{config.subset_seed}"
    )
    keep = set(train_docs[: math.ceil(config.finetune_subset * len(train_docs))])
    for doc in train_docs:
        if doc not in keep:
            split_of[doc] = "unassigned"  # outside the fine-tuning subset: not used
    return [s.model_copy(update={"split": split_of[s.doc_key]}) for s in samples]


def check_no_leakage(samples: Sequence[PrivateSample]) -> None:
    """Every document in exactly one split.

    Raises:
        ValueError: if a document appears in two splits.
    """
    splits: dict[str, set[str]] = {}
    for s in samples:
        splits.setdefault(s.doc_key, set()).add(s.split)
    leaked = sum(len(v) > 1 for v in splits.values())
    if leaked:
        raise ValueError(f"{leaked} documents appear in more than one split")


def intake(
    csv_path: Path,
    images_root: Path,
    config: IntakeConfig,
    annotations: Path | None = None,
) -> IntakeResult:
    """Validate, deduplicate, split and summarize the company dataset.

    Args:
        csv_path: The company CSV.
        images_root: ``image_path`` is relative to this folder.
        config: Split and subset settings.
        annotations: Review file of the annotation tool, overlaid on the CSV if it exists.
    """
    rows = read_rows(csv_path)
    n_rows = len(rows)
    review: dict[str, Any] | None = None
    if annotations is not None and annotations.is_file():
        from mrz.private.annotations import apply_annotations, read_annotations

        rows, review = apply_annotations(rows, read_annotations(annotations), config)
    samples: list[PrivateSample] = []
    problems: Counter[str] = Counter()
    if review and review["excluded"]:
        problems["excluded in review"] = review["excluded"]
    seen: set[str] = set()
    given: dict[str, set[str]] = {}  # doc_key -> splits named in the optional `split` column
    for row in track(rows, "intake", len(rows), "row"):
        split = (row.get("split") or "").strip().lower()
        if split and split not in _SPLITS:
            problems["unknown split value"] += 1
            continue
        try:
            sample = validate_row(row, images_root, config.default_capture)
        except ValueError as exc:
            problems[str(exc)] += 1
            continue
        if sample.sample_id in seen:
            problems["duplicate image_path"] += 1
            continue
        seen.add(sample.sample_id)
        samples.append(sample)
        if split:
            given.setdefault(sample.doc_key, set()).add(split)
    conflicting = sum(len(v) > 1 for v in given.values())
    if conflicting:
        raise ValueError(f"the split column puts {conflicting} documents in several splits")
    fixed: dict[str, Split] = {k: cast(Split, next(iter(v))) for k, v in given.items()}
    samples = assign_splits(samples, config, fixed)
    check_no_leakage(samples)
    report = summarize(samples, rows=n_rows, problems=problems, config=config)
    if review is not None:
        report["review"] = review
    logger.info("intake: %d of %d rows usable", len(samples), n_rows)
    return IntakeResult(samples, report)


def summarize(
    samples: Sequence[PrivateSample],
    rows: int = 0,
    problems: Counter[str] | None = None,
    config: IntakeConfig | None = None,
) -> dict[str, Any]:
    """Aggregate counts only (safe to transfer)."""
    by_split_docs: dict[str, set[str]] = {}
    for s in samples:
        by_split_docs.setdefault(s.split, set()).add(s.doc_key)
    return {
        "rows": rows,
        "usable_images": len(samples),
        "excluded_rows": dict(problems or {}),
        "documents": len({s.doc_key for s in samples}),
        "images_by_split": dict(Counter(s.split for s in samples)),
        "documents_by_split": {k: len(v) for k, v in by_split_docs.items()},
        "images_by_format": dict(Counter(s.mrz_format for s in samples)),
        "images_by_capture": dict(Counter(s.capture for s in samples)),
        "check_digits_valid_share": round(
            sum(s.checks_ok for s in samples) / max(1, len(samples)), 4
        ),
        "with_mrz_quad": sum(s.mrz_quad is not None for s in samples),
        "config": None if config is None else config.model_dump(mode="json"),
    }


def write_samples(samples: Iterable[PrivateSample], path: Path) -> None:
    """On-prem JSON Lines (contains MRZ text: never transfer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(s.model_dump_json() + "\n")


def read_samples(path: Path) -> list[PrivateSample]:
    """Read ``write_samples`` output."""
    with path.open(encoding="utf-8") as fh:
        return [PrivateSample.model_validate_json(line) for line in fh if line.strip()]
