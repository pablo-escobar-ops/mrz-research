"""Transferable reports: aggregates only, scanned for leaks before they may leave.

CLAUDE.md: private data never leaves the premises; reporting is aggregate-only and MRZ text is
personal data. Everything under ``<workdir>/report/`` is meant to be copied off the machine,
so every writer here produces counts and metrics only, and ``scan_for_leaks`` checks the whole
directory for anything identifying taken from the company CSV: full MRZ lines, document
numbers, name tokens, raw document ids and image file names. A hit raises ``PrivacyLeakError``.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from mrz.core.alphabet import FILLER
from mrz.core.errors import MrzError
from mrz.core.parse import parse_mrz
from mrz.private.intake import read_rows

_MIN_TOKEN = 4  # shorter name/number fragments are too common to be identifying
# Digit-only secrets (numeric ids, file stems, document numbers) must match a whole number and
# be at least this long: a 4-digit id would otherwise hit metrics such as "0.9615384".
_MIN_NUMERIC = 6


class PrivacyLeakError(RuntimeError):
    """A report file contains identifying content from the company dataset."""


def write_json(report_dir: Path, name: str, payload: Any) -> Path:
    """Write an aggregate payload to ``<report_dir>/<name>.json``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def write_text(report_dir: Path, name: str, text: str) -> Path:
    """Write a Markdown summary to ``<report_dir>/<name>``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / name
    path.write_text(text, encoding="utf-8")
    return path


def secrets_from_csv(csv_path: Path) -> set[str]:
    """Identifying strings of the company dataset (kept in memory only)."""
    secrets: set[str] = set()
    for row in read_rows(csv_path):
        lines = [
            (row.get(k) or "").strip().upper()
            for k in ("mrz_line1", "mrz_line2", "mrz_line3")
            if (row.get(k) or "").strip()
        ]
        secrets.update(line for line in lines if len(line) >= _MIN_TOKEN)
        doc_id = (row.get("doc_id") or "").strip()
        if len(doc_id) >= _MIN_TOKEN:
            secrets.add(doc_id)
        name = Path((row.get("image_path") or "").strip()).stem
        if len(name) >= _MIN_TOKEN:
            secrets.add(name)
        try:
            record = parse_mrz(lines)
        except (MrzError, ValueError, IndexError):
            continue
        number = record.document_number.strip(FILLER)
        if len(number) >= _MIN_TOKEN:
            secrets.add(number)
        for token in re.split(r"[\s<]+", f"{record.surname} {record.given_names}"):
            if len(token) >= _MIN_TOKEN:
                secrets.add(token)
    return secrets


def scan_for_leaks(report_dir: Path, secrets: Iterable[str]) -> list[tuple[str, str]]:
    """``(file, kind)`` of every report file containing a secret (case-insensitive).

    The secret itself is never returned or logged.
    """
    needles = [
        re.compile(rf"(?<!\d){re.escape(s)}(?!\d)") if s.isdigit() else re.compile(re.escape(s))
        for s in {s.upper() for s in secrets if s}
        if not s.isdigit() or len(s) >= _MIN_NUMERIC
    ]
    hits: list[tuple[str, str]] = []
    for path in sorted(p for p in report_dir.rglob("*") if p.is_file()):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").upper()
        except OSError:
            hits.append((path.name, "unreadable"))
            continue
        if any(needle.search(text) for needle in needles):
            hits.append((path.name, "identifying content from the company dataset"))
    return hits


def assert_no_leaks(report_dir: Path, csv_path: Path) -> int:
    """Scan ``report_dir``; raise if anything identifying is found.

    Returns:
        Number of files scanned.

    Raises:
        PrivacyLeakError: listing the offending file names (never their content).
    """
    hits = scan_for_leaks(report_dir, secrets_from_csv(csv_path))
    if hits:
        files = sorted({name for name, _ in hits})
        raise PrivacyLeakError(
            f"report files contain identifying content: {files}; do not transfer"
        )
    return sum(1 for p in report_dir.rglob("*") if p.is_file())
