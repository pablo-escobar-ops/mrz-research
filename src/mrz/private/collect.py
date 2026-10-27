"""Collect the company dataset from object storage, on the company machine (notebook 09, §2).

1. **Labels** (StorageGRID, S3 API): every JSON file under
   ``s3://<labels.bucket>/<labels.prefix>d=YYYY-MM-DD/`` (all day folders, or a date range),
   mirrored to ``<labels_dir>/d=YYYY-MM-DD/``. Files already downloaded with the same size are
   skipped, so re-running only fetches new days.
2. **Parsing**: each record's ``fields.image_id`` (the MinIO object id of the image) and
   ``fields.mrz_text`` (the whole MRZ as one string) become MRZ lines (``mrz_lines``: a TD3
   passport is 88 characters = 2 lines of 44). Unusable records are counted by reason, never
   shown. An image labelled on several days keeps its latest label.
3. **Images** (MinIO, S3 API): ``<images.bucket>/<images.key_template>`` for every parsed
   record, to ``<images_root>/<image_id>.<ext>`` (extension from the file's magic bytes), in
   parallel, skipping images already on disk, written atomically.
4. **CSV** in the intake contract (``mrz.private.intake``), one row per downloaded image, with
   ``doc_id`` derived from the MRZ (``document_id``: same passport -> same id, so several photos
   of one passport stay in one split) and a ``split`` column from ``document_split`` (a seeded
   hash per document: adding days never moves a document between splits).

Credentials never go into configs or reports: pass them at run time (notebook cell, or the
environment variables read by ``credentials_from_env``). Everything written here is on-prem
data (``private_data/``); the returned reports hold counts only.
"""

import contextlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr

from mrz.core.alphabet import FILLER, is_mrz_text
from mrz.core.errors import MrzError
from mrz.core.parse import parse_mrz
from mrz.data.schema import Capture
from mrz.private.intake import IntakeConfig, document_split
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger
from mrz.utils.progress import bar, track

logger = get_logger(__name__)

CSV_COLUMNS = (
    "image_path",
    "doc_id",
    "mrz_line1",
    "mrz_line2",
    "mrz_line3",
    "capture",
    "mrz_quad",
    "split",
    "image_id",
)
# Total MRZ length -> line lengths (ICAO 9303): TD3 passports, TD2, TD1 ID cards.
LAYOUTS: dict[int, tuple[int, ...]] = {88: (44, 44), 72: (36, 36), 90: (30, 30, 30)}
_DAY = re.compile(r"d=(\d{4}-\d{2}-\d{2})/?$")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


# --- configuration ------------------------------------------------------------------------


class S3Endpoint(StrictModel):
    """An S3-compatible server (StorageGRID, MinIO). No credentials here."""

    endpoint_url: str = ""  # e.g. https://storagegrid.company.local:10443
    region: str = "us-east-1"  # StorageGRID / MinIO accept any region name
    verify_tls: bool | str = True  # False, or the path of the company CA bundle (PEM)
    addressing_style: Literal["path", "virtual", "auto"] = "path"  # path suits on-prem servers
    max_attempts: int = Field(5, ge=1)  # botocore retries (standard mode)


class LabelSource(StrictModel):
    """Where the label JSON files are."""

    endpoint: S3Endpoint = Field(default_factory=S3Endpoint)
    bucket: str = "analytics"
    prefix: str = "extractions/staging/"  # contains the d=YYYY-MM-DD/ folders
    suffix: str = ".json"
    days_from: date | None = None  # inclusive; None = from the first day folder
    days_to: date | None = None  # inclusive; None = up to the last day folder


class ImageSource(StrictModel):
    """Where the images are: ``fields.image_id`` names an object of this bucket."""

    endpoint: S3Endpoint = Field(default_factory=S3Endpoint)
    bucket: str = ""
    key_template: str = "{image_id}"  # e.g. "images/{image_id}.jpg" if keys carry more


class CollectConfig(StrictModel):
    """``configs/private/onprem.yaml``: ``collect`` (output paths come from the top level)."""

    labels: LabelSource = Field(default_factory=LabelSource)
    images: ImageSource = Field(default_factory=ImageSource)
    labels_dir: Path = Path("private_data/labels")
    workers: int = Field(16, ge=1)  # parallel downloads
    capture: Capture | None = None  # written to the CSV when known for all images


@dataclass(frozen=True, slots=True)
class S3Credentials:
    """Access key pair; the secret is never printed (``SecretStr``)."""

    access_key: str
    secret_key: SecretStr

    def __repr__(self) -> str:
        return f"S3Credentials(access_key={self.access_key[:4]}…, secret_key=**********)"


def credentials_from_env(name: str) -> S3Credentials | None:
    """``<NAME>_ACCESS_KEY`` / ``<NAME>_SECRET_KEY`` from the environment, if both are set."""
    access, secret = os.environ.get(f"{name}_ACCESS_KEY"), os.environ.get(f"{name}_SECRET_KEY")
    if not access or not secret:
        return None
    return S3Credentials(access, SecretStr(secret))


def ask_credentials(name: str, server: str) -> S3Credentials:
    """Credentials from the environment (``credentials_from_env(name)``), else a hidden prompt.

    Args:
        name: Environment prefix, e.g. ``MRZ_STORAGEGRID``.
        server: Shown in the prompt, e.g. ``StorageGRID``.
    """
    import getpass

    found = credentials_from_env(name)
    if found is not None:
        logger.info("%s credentials from %s_ACCESS_KEY / %s_SECRET_KEY", server, name, name)
        return found
    access = getpass.getpass(f"{server} access key: ").strip()
    secret = getpass.getpass(f"{server} secret key: ").strip()
    if not access or not secret:
        raise ValueError(f"{server}: access key and secret key are both required")
    return S3Credentials(access, SecretStr(secret))


def make_client(endpoint: S3Endpoint, credentials: S3Credentials, workers: int = 16) -> Any:
    """A boto3 S3 client for ``endpoint`` (thread-safe; one connection per worker).

    Raises:
        ValueError: if ``endpoint.endpoint_url`` is empty.
    """
    import boto3
    from botocore.config import Config

    if not endpoint.endpoint_url:
        raise ValueError("set the endpoint URL of the S3 server")
    return boto3.client(
        "s3",
        endpoint_url=endpoint.endpoint_url,
        region_name=endpoint.region,
        aws_access_key_id=credentials.access_key,
        aws_secret_access_key=credentials.secret_key.get_secret_value(),
        verify=endpoint.verify_tls,
        config=Config(
            retries={"max_attempts": endpoint.max_attempts, "mode": "standard"},
            s3={"addressing_style": endpoint.addressing_style},
            max_pool_connections=max(10, workers),
        ),
    )


# --- 1. labels ----------------------------------------------------------------------------


def _pages(client: Any, **kwargs: Any) -> Iterable[dict[str, Any]]:
    yield from client.get_paginator("list_objects_v2").paginate(**kwargs)


def list_days(client: Any, source: LabelSource) -> list[str]:
    """The ``YYYY-MM-DD`` day folders under the label prefix, within the configured range."""
    days = []
    for page in _pages(client, Bucket=source.bucket, Prefix=source.prefix, Delimiter="/"):
        for common in page.get("CommonPrefixes", []):
            match = _DAY.search(common["Prefix"])
            if match:
                days.append(match.group(1))
    lo = source.days_from.isoformat() if source.days_from else ""
    hi = source.days_to.isoformat() if source.days_to else "9999"
    return sorted(d for d in set(days) if lo <= d <= hi)


def download_labels(
    client: Any, source: LabelSource, labels_dir: Path, days: Sequence[str] | None = None
) -> dict[str, Any]:
    """Mirror the label files of ``days`` (default: ``list_days``) to ``labels_dir``.

    Returns:
        Counts: ``{"days": {day: files}, "downloaded": n, "up_to_date": n}``.
    """
    days = list(days) if days is not None else list_days(client, source)
    objects: list[tuple[str, str, int]] = []  # (day, key, size)
    for day in track(days, "list label folders", len(days), "day"):
        prefix = f"{source.prefix}d={day}/"
        for page in _pages(client, Bucket=source.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(source.suffix):
                    objects.append((day, obj["Key"], int(obj["Size"])))
    downloaded = 0
    for day, key, size in track(objects, "download labels", len(objects), "file"):
        target = labels_dir / f"d={day}" / key.rsplit("/", 1)[-1]
        if target.is_file() and target.stat().st_size == size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        client.download_file(source.bucket, key, str(part))
        part.replace(target)
        downloaded += 1
    per_day = Counter(day for day, _, _ in objects)
    logger.info("labels: %d files in %d days (%d new)", len(objects), len(days), downloaded)
    return {
        "days": {d: per_day[d] for d in days},
        "files": len(objects),
        "downloaded": downloaded,
        "up_to_date": len(objects) - downloaded,
    }


# --- 2. parsing ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Label:
    """One labelled image (on-prem only: contains MRZ text)."""

    image_id: str
    lines: tuple[str, ...]
    day: str
    doc_id: str


def mrz_lines(text: str) -> tuple[str, ...]:
    """The MRZ lines of a single-string label.

    Line breaks, if present, separate the lines. Otherwise the string is cut by its length
    (``LAYOUTS``: a TD3 passport is 88 characters -> 2 x 44). Whitespace is dropped, or read as
    ``<`` fillers when only that gives a valid length (labels typed with spaces).

    Raises:
        ValueError: with a content-free reason.
    """
    text = text.strip().upper()
    parts = [p.strip() for p in re.split(r"[\r\n]+", text) if p.strip()]
    if len(parts) > 1:
        lines = tuple(re.sub(r"\s+", "", p) for p in parts)
        if tuple(len(p) for p in lines) not in LAYOUTS.values():
            raise ValueError("mrz_text line lengths match no ICAO layout")
    else:
        for flat in (re.sub(r"\s+", "", text), re.sub(r"\s", FILLER, text)):
            if len(flat) in LAYOUTS:
                break
        else:
            raise ValueError("mrz_text length matches no ICAO layout")
        cuts: list[str] = []
        for n in LAYOUTS[len(flat)]:
            cuts.append(flat[sum(map(len, cuts)) :][:n])
        lines = tuple(cuts)
    if not all(is_mrz_text(line) for line in lines):
        raise ValueError("characters outside the MRZ alphabet")
    return lines


def document_id(lines: Sequence[str], image_id: str) -> tuple[str, bool]:
    """Identity of the physical document: issuing state, document number and birth date.

    Photos of the same passport get the same id (so they share a split). Returns
    ``(doc_id, from_mrz)``; without a readable document number the image is its own document.
    """
    try:
        record = parse_mrz(lines)
    except (MrzError, ValueError, IndexError):
        return f"image:{image_id}", False
    number = record.document_number.strip(FILLER)
    if not number:
        return f"image:{image_id}", False
    return f"{record.issuing_state}-{number}-{record.birth_date}", True


def read_records(path: Path) -> list[Any]:
    """Records of one label file: a JSON object, a JSON array, or JSON Lines.

    Raises:
        ValueError: if the file is not JSON in any of these shapes.
    """
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise ValueError("unreadable JSON file") from exc
    return data if isinstance(data, list) else [data]


def label_files(labels_dir: Path) -> list[tuple[str, Path]]:
    """``(day, file)`` of every downloaded label file, oldest day first."""
    out = []
    for folder in sorted(labels_dir.glob("d=*")):
        match = _DAY.search(folder.name)
        if match and folder.is_dir():
            out += [(match.group(1), f) for f in sorted(folder.iterdir()) if f.is_file()]
    return [(d, f) for d, f in out if not f.name.endswith(".part")]


def parse_labels(files: Sequence[tuple[str, Path]]) -> tuple[list[Label], dict[str, Any]]:
    """Labels of all files (later days win for an image labelled twice) and a count report."""
    problems: Counter[str] = Counter()
    by_image: dict[str, Label] = {}
    records_per_day: Counter[str] = Counter()
    for day, path in track(files, "parse labels", len(files), "file"):
        try:
            records = read_records(path)
        except (OSError, UnicodeDecodeError, ValueError):
            problems["unreadable JSON file"] += 1
            continue
        for record in records:
            records_per_day[day] += 1
            fields = record.get("fields") if isinstance(record, dict) else None
            image_id = str((fields or {}).get("image_id") or "").strip()
            text = (fields or {}).get("mrz_text")
            if not image_id or not isinstance(text, str) or not text.strip():
                problems["record without fields.image_id or fields.mrz_text"] += 1
                continue
            try:
                lines = mrz_lines(text)
            except ValueError as exc:
                problems[str(exc)] += 1
                continue
            doc_id, from_mrz = document_id(lines, image_id)
            if not from_mrz:
                problems["no document number: image is its own document (kept)"] += 1
            if image_id in by_image:
                problems["image labelled more than once: latest label kept"] += 1
            by_image[image_id] = Label(image_id, lines, day, doc_id)
    labels = list(by_image.values())
    valid = 0
    for label in labels:
        with contextlib.suppress(MrzError, ValueError, IndexError):
            valid += parse_mrz(label.lines).is_valid
    report = {
        "files": len(files),
        "records": sum(records_per_day.values()),
        "records_per_day": dict(sorted(records_per_day.items())),
        "labels": len(labels),
        "documents": len({lb.doc_id for lb in labels}),
        "problems": dict(problems),
        "lines_per_label": dict(Counter(len(lb.lines) for lb in labels)),
        "check_digits_valid_share": round(valid / max(1, len(labels)), 4),
    }
    logger.info("labels: %d usable of %d records", len(labels), report["records"])
    return labels, report


# --- 3. images ----------------------------------------------------------------------------


def image_extension(head: bytes) -> str | None:
    """File extension from the first bytes of an image, or None if not a supported image."""
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head.startswith(b"BM"):
        return ".bmp"
    return None


def safe_name(image_id: str) -> str:
    """File-name stem for an image id (path separators and odd characters replaced)."""
    return _UNSAFE.sub("_", image_id)


def _error_reason(exc: Exception) -> str:
    code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
    if code in ("NoSuchKey", "404", "NotFound"):
        return "image not found in the bucket"
    if code in ("AccessDenied", "403"):
        return "access denied"
    return f"download error ({code or type(exc).__name__})"


def download_images(
    client: Any,
    source: ImageSource,
    labels: Sequence[Label],
    images_root: Path,
    workers: int = 16,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Download every labelled image not yet on disk.

    Returns:
        ``image_id -> path relative to images_root`` for every image available locally, and a
        count report (``downloaded``, ``already_present``, ``failed`` by reason).

    Raises:
        ValueError: if ``source.bucket`` is empty.
    """
    if not source.bucket:
        raise ValueError("set the MinIO bucket that holds the images")
    images_root.mkdir(parents=True, exist_ok=True)
    present = {p.stem: p.name for p in images_root.iterdir() if p.is_file() and p.suffix}
    paths = {
        lb.image_id: present[safe_name(lb.image_id)]
        for lb in labels
        if safe_name(lb.image_id) in present
    }
    todo = [lb.image_id for lb in labels if lb.image_id not in paths]
    failed: Counter[str] = Counter()

    def fetch(image_id: str) -> tuple[str, str | None, str | None]:
        key = source.key_template.format(image_id=image_id)
        try:
            body = client.get_object(Bucket=source.bucket, Key=key)["Body"].read()
        except Exception as exc:  # one bad object must not stop thousands of downloads
            return image_id, None, _error_reason(exc)
        ext = image_extension(body[:16])
        if ext is None:
            return image_id, None, "not a supported image format"
        name = safe_name(image_id) + ext
        part = images_root / (name + ".part")
        part.write_bytes(body)
        part.replace(images_root / name)
        return image_id, name, None

    with ThreadPoolExecutor(workers) as pool, bar("download images", len(todo), "img") as pbar:
        for future in as_completed([pool.submit(fetch, i) for i in todo]):
            image_id, name, error = future.result()
            if name is not None:
                paths[image_id] = name
            else:
                failed[str(error)] += 1
            pbar.update(1)
    report = {
        "labelled": len(labels),
        "already_present": len(labels) - len(todo),
        "downloaded": len(todo) - sum(failed.values()),
        "failed": dict(failed),
    }
    logger.info(
        "images: %d downloaded, %d already present, %d failed",
        report["downloaded"],
        report["already_present"],
        sum(failed.values()),
    )
    return paths, report


# --- 4. CSV -------------------------------------------------------------------------------


def write_dataset_csv(
    labels: Sequence[Label],
    paths: dict[str, str],
    csv_path: Path,
    intake: IntakeConfig,
    capture: Capture | None = None,
) -> dict[str, Any]:
    """The intake CSV: one row per label whose image is on disk, with a per-document split.

    Returns:
        Counts: images and documents per split, and labels left out (no image).
    """
    import csv

    rows = []
    for label in sorted(labels, key=lambda lb: lb.image_id):
        if label.image_id not in paths:
            continue
        lines = [*label.lines, "", ""][:3]
        rows.append(
            {
                "image_path": paths[label.image_id],
                "doc_id": label.doc_id,
                "mrz_line1": lines[0],
                "mrz_line2": lines[1],
                "mrz_line3": lines[2],
                "capture": capture or "",
                "mrz_quad": "",
                "split": document_split(label.doc_id, intake),
                "image_id": label.image_id,
            }
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    part = csv_path.with_name(csv_path.name + ".part")
    with part.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    part.replace(csv_path)
    docs: dict[str, set[str]] = {}
    for row in rows:
        docs.setdefault(row["split"], set()).add(row["doc_id"])
    report = {
        "rows": len(rows),
        "labels_without_image": len(labels) - len(rows),
        "images_by_split": dict(Counter(row["split"] for row in rows)),
        "documents_by_split": {k: len(v) for k, v in docs.items()},
    }
    logger.info("wrote %s: %d rows", csv_path, len(rows))
    return report
