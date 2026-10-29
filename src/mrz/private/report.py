"""Transferable reports: aggregates only, scanned for leaks before they may leave.

CLAUDE.md: private data never leaves the premises; reporting is aggregate-only and MRZ text is
personal data. Everything under ``<workdir>/report/`` is meant to be copied off the machine,
so every writer here produces counts and metrics only, and ``scan_for_leaks`` checks the whole
directory for anything identifying taken from the company CSV: full MRZ lines, document
numbers, name tokens, raw document ids and image file names. A hit raises ``PrivacyLeakError``.
"""

import json
import re
from collections.abc import Iterable, Mapping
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


def secrets_from_csv(csv_path: Path) -> dict[str, str]:
    """Identifying strings of the company dataset -> their kind (kept in memory only)."""
    secrets: dict[str, str] = {}

    def add(value: str, kind: str) -> None:
        if len(value) >= _MIN_TOKEN:
            secrets.setdefault(value.upper(), kind)

    for row in read_rows(csv_path):
        lines = [
            (row.get(k) or "").strip().upper()
            for k in ("mrz_line1", "mrz_line2", "mrz_line3")
            if (row.get(k) or "").strip()
        ]
        for line in lines:
            add(line, "an MRZ line")
        add((row.get("doc_id") or "").strip(), "a document id")
        add(Path((row.get("image_path") or "").strip()).stem, "an image file name")
        add((row.get("image_id") or "").strip(), "an image id")
        try:
            record = parse_mrz(lines)
        except (MrzError, ValueError, IndexError):
            continue
        add(record.document_number.strip(FILLER), "a document number")
        for token in re.split(r"[\s<]+", f"{record.surname} {record.given_names}"):
            add(token, "a name")
    return secrets


def _pattern(secret: str) -> re.Pattern[str]:
    """How a secret is searched for in upper-cased report text.

    * digits only: a whole number (a 6-digit id must not match inside "0.961538");
    * letters only (names): a whole word, so a name such as ABEL is found as "ABEL" or in
      "ERIKSSON<<ABEL" but not inside the report word "LABELS";
    * anything else (MRZ lines, document numbers, ids): anywhere, also when followed by more
      characters (a document number with its check digit).
    """
    escaped = re.escape(secret)
    if secret.isdigit():
        return re.compile(rf"(?<!\d){escaped}(?!\d)")
    if secret.isalpha():
        return re.compile(rf"(?<![A-Z]){escaped}(?![A-Z])")
    return re.compile(escaped)


def scan_for_leaks(
    report_dir: Path, secrets: Mapping[str, str] | Iterable[str]
) -> list[tuple[str, str]]:
    """``(file, what was found)`` for every report file containing a secret (case-insensitive).

    ``what`` names the kind of secret and the line (``"a name on line 12"``), never the
    secret itself, so a hit can be checked without the report or the log exposing it.
    """
    kinds = secrets if isinstance(secrets, Mapping) else dict.fromkeys(secrets, "identifying text")
    needles = [
        (_pattern(s), kind)
        for s, kind in {k.upper(): v for k, v in kinds.items() if k}.items()
        if not s.isdigit() or len(s) >= _MIN_NUMERIC
    ]
    hits: list[tuple[str, str]] = []
    for path in sorted(p for p in report_dir.rglob("*") if p.is_file()):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").upper()
        except OSError:
            hits.append((path.name, "unreadable"))
            continue
        found: dict[str, int] = {}  # kind -> first line
        for needle, kind in needles:
            match = needle.search(text)
            if match and kind not in found:
                found[kind] = text.count("\n", 0, match.start()) + 1
        hits += [(path.name, f"{kind} on line {line}") for kind, line in sorted(found.items())]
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
        found = "; ".join(f"{name}: {what}" for name, what in hits)
        raise PrivacyLeakError(
            f"report files contain identifying content from the company CSV ({found}); "
            "do not transfer"
        )
    return sum(1 for p in report_dir.rglob("*") if p.is_file())
