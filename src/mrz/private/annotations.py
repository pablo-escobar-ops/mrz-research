"""Human review of the company images: MRZ corners and verified MRZ text (on-prem only).

The review tool (``python -m mrz.private annotate``, ``mrz.private.annotator``) stores one
record per reviewed image in ``annotations`` (JSON Lines, default
``private_data/annotations.jsonl``):

* ``done``: the image was checked. ``mrz_quad`` holds the MRZ block corners (TL, TR, BR, BL of
  the text block, in pixels of the displayed image, as the CSV's ``mrz_quad``) and ``lines`` the
  MRZ exactly as printed, corrected where the label was wrong. ``capture`` overrides the CSV.
* ``flagged``: left for later; the CSV row is used unchanged.
* ``excluded``: the image is dropped from the dataset (no MRZ, unreadable, wrong document).

The company CSV is never edited (``collect`` rewrites it from the label server); ``intake``
overlays the reviews on it (``apply_annotations``). A corrected MRZ can change the document
identity that ``collect`` derived from it (issuing state + number + birth date): the row then
gets the new ``doc_id`` and, if the CSV carries splits, that document's split
(``document_split``), so the split stays a function of the document. Reviews hold MRZ text: the
file is on-prem data, like the CSV.
"""

import contextlib
import json
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import model_validator

from mrz.core.alphabet import is_mrz_text
from mrz.core.errors import MrzError
from mrz.core.formats import infer_format
from mrz.data.schema import Capture, QuadT
from mrz.private.collect import document_id
from mrz.private.intake import IntakeConfig, document_split
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

Status = Literal["done", "flagged", "excluded"]
ExcludeReason = Literal["no_mrz", "unreadable", "wrong_document", "other"]
LINE_COLUMNS = ("mrz_line1", "mrz_line2", "mrz_line3")


class Annotation(StrictModel):
    """The review of one image (keyed by ``image_path``, relative to the images root)."""

    image_path: str
    status: Status
    mrz_quad: QuadT | None = None
    lines: tuple[str, ...] = ()
    capture: Capture | None = None
    reason: ExcludeReason | None = None
    updated: str = ""  # UTC ISO time of the last save

    @model_validator(mode="after")
    def _check(self) -> "Annotation":
        if self.status == "excluded" and self.reason is None:
            raise ValueError("an excluded image needs a reason")
        if self.status == "done":
            if not all(is_mrz_text(line) for line in self.lines):
                raise ValueError("characters outside the MRZ alphabet")
            try:
                infer_format(self.lines)
            except MrzError as exc:
                raise ValueError("line count/length matches no ICAO layout") from exc
        return self


def normalize_path(path: str) -> str:
    """The key of an image: its CSV ``image_path`` with forward slashes, stripped."""
    return path.strip().replace("\\", "/")


def now_utc() -> str:
    """Current UTC time, ISO 8601 to the second."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_annotations(path: Path) -> dict[str, Annotation]:
    """``image_path -> Annotation`` (empty if the file does not exist; later lines win)."""
    if not path.is_file():
        return {}
    out: dict[str, Annotation] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = Annotation.model_validate_json(line)
                out[normalize_path(item.image_path)] = item
    return out


def write_annotations(annotations: Iterable[Annotation], path: Path) -> None:
    """Write all reviews atomically (sorted by image path, one JSON object per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8", newline="\n") as fh:
        for item in sorted(annotations, key=lambda a: a.image_path):
            fh.write(item.model_dump_json() + "\n")
    part.replace(path)


class AnnotationStore:
    """Thread-safe reviews backed by a JSON Lines file (rewritten atomically on every change)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._items = read_annotations(path)

    def get(self, image_path: str) -> Annotation | None:
        """The review of an image, if any."""
        return self._items.get(normalize_path(image_path))

    def put(self, annotation: Annotation) -> Annotation:
        """Save a review (stamped with the current time) and return it."""
        stamped = annotation.model_copy(
            update={"image_path": normalize_path(annotation.image_path), "updated": now_utc()}
        )
        with self._lock:
            self._items[stamped.image_path] = stamped
            write_annotations(self._items.values(), self.path)
        return stamped

    def remove(self, image_path: str) -> None:
        """Forget the review of an image (no-op if there is none)."""
        with self._lock:
            if self._items.pop(normalize_path(image_path), None) is not None:
                write_annotations(self._items.values(), self.path)

    def all(self) -> dict[str, Annotation]:
        """A snapshot of every review."""
        with self._lock:
            return dict(self._items)


def format_quad(quad: QuadT) -> str:
    """The CSV form of a quad: ``x1 y1 x2 y2 x3 y3 x4 y4`` (two decimals)."""
    return " ".join(f"{v:.2f}" for point in quad for v in point)


def row_lines(row: dict[str, str]) -> tuple[str, ...]:
    """The MRZ lines of a CSV row, as ``intake`` reads them."""
    return tuple(
        (row.get(c) or "").strip().upper() for c in LINE_COLUMNS if (row.get(c) or "").strip()
    )


def _derived_doc_id(row: dict[str, str]) -> bool:
    """True if the row's ``doc_id`` was derived from its MRZ by ``collect``."""
    image_id = (row.get("image_id") or "").strip()
    if not image_id:
        return False
    with contextlib.suppress(MrzError, ValueError, IndexError):
        return document_id(row_lines(row), image_id)[0] == (row.get("doc_id") or "").strip()
    return False


def apply_annotation(
    row: dict[str, str], annotation: Annotation, config: IntakeConfig
) -> tuple[dict[str, str], set[str]]:
    """One ``done`` review applied to a CSV row; returns the new row and what changed."""
    new = dict(row)
    changed: set[str] = set()
    if annotation.lines and annotation.lines != row_lines(row):
        for column, text in zip(LINE_COLUMNS, [*annotation.lines, "", ""], strict=False):
            new[column] = text
        changed.add("text")
        if _derived_doc_id(row):
            doc, _ = document_id(annotation.lines, row["image_id"].strip())
            if doc != row["doc_id"].strip():
                new["doc_id"] = doc
                if (row.get("split") or "").strip():
                    new["split"] = document_split(doc, config)
                changed.add("doc_id")
    if annotation.mrz_quad is not None:
        new["mrz_quad"] = format_quad(annotation.mrz_quad)
        changed.add("quad")
    if annotation.capture is not None:
        new["capture"] = annotation.capture
    return new, changed


def apply_annotations(
    rows: Sequence[dict[str, str]],
    annotations: dict[str, Annotation],
    config: IntakeConfig,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Overlay the reviews on the CSV rows (``intake``).

    Returns:
        The rows to validate (excluded images left out) and aggregate counts (safe to
        transfer): reviews by status, MRZ corners and texts applied, document ids changed,
        and reviews whose image is no longer in the CSV.
    """
    counts: Counter[str] = Counter()
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        key = normalize_path(row.get("image_path") or "")
        annotation = annotations.get(key)
        if annotation is None:
            out.append(row)
            continue
        seen.add(key)
        counts[annotation.status] += 1
        if annotation.status == "excluded":
            continue
        if annotation.status == "flagged":
            out.append(row)
            continue
        new, changed = apply_annotation(row, annotation, config)
        counts.update(f"{c}_applied" for c in changed)
        out.append(new)
    counts["not_in_csv"] = len(set(annotations) - seen)
    report = {
        k: counts[k]
        for k in (
            "done",
            "flagged",
            "excluded",
            "quad_applied",
            "text_applied",
            "doc_id_applied",
            "not_in_csv",
        )
    }
    logger.info(
        "reviews: %d done, %d excluded, %d corrected texts",
        counts["done"],
        counts["excluded"],
        counts["text_applied"],
    )
    return out, report


def to_json(annotation: Annotation | None) -> dict[str, Any] | None:
    """JSON-ready form of a review (for the tool's API)."""
    return None if annotation is None else json.loads(annotation.model_dump_json())
