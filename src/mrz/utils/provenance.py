"""Provenance records: what code, environment and input files produced an artefact.

Used by run directories (``mrz.utils.run``) and by data artefacts written outside runs
(manifests, caches), so every number in ``docs/RESULTS.md`` can be traced back to:

* the code: git commit, dirty flag and, if dirty, the uncommitted diff;
* the environment: every installed distribution with its version;
* the inputs: sha256 of each consumed file (manifests, cache indexes, checkpoints, fonts).
"""

import hashlib
import json
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20
REPO_ROOT = Path(__file__).resolve().parents[3]  # src/mrz/utils/provenance.py -> repository


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path: Path) -> dict[str, Any]:
    """``{path, sha256, bytes}`` of a file, or ``{path, missing: True}``."""
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def now_utc() -> str:
    """Current time as an ISO 8601 UTC timestamp (seconds)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def git_info(repo: Path | None = None) -> dict[str, Any]:
    """Commit sha and dirty flag of the code that is running (None values outside git).

    Args:
        repo: Repository to inspect. Default: the checkout this package is imported from
            (``src/mrz/..``), not the working directory: on Colab the notebook runs in
            ``/content`` while the code lives in ``/content/mrz-research``. ``dirty`` only
            counts tracked files (an editable install adds untracked build metadata).

    An on-prem bundle (``mrz.bundle``) has no ``.git``: then the commit comes from its
    ``BUNDLE_MANIFEST.json`` and ``dirty`` means "a bundled file changed since packaging".
    """
    repo = repo or REPO_ROOT
    if not (repo / ".git").exists():  # else git would report an enclosing repository
        if (repo / BUNDLE_MANIFEST).is_file():
            return _bundle_git_info(repo)
        return {"sha": None, "dirty": None}
    sha = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return {
        "sha": sha.strip() if sha else None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


BUNDLE_MANIFEST = "BUNDLE_MANIFEST.json"


def _bundle_git_info(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / BUNDLE_MANIFEST).read_text(encoding="utf-8"))
    changed = any(
        not (root / rel).is_file() or sha256_file(root / rel) != expected
        for rel, expected in manifest.get("files", {}).items()
    )
    return {"sha": manifest.get("git", {}).get("sha"), "dirty": changed, "source": "bundle"}


def git_diff(repo: Path | None = None) -> str:
    """Uncommitted changes to tracked files (``git diff HEAD``), empty if clean or no git."""
    return _git(repo or REPO_ROOT, "diff", "HEAD") or ""


def installed_packages() -> dict[str, str]:
    """Every installed distribution, ``{name: version}``, sorted by lower-case name."""
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            found.setdefault(name, dist.version)
    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


def freeze(packages: Mapping[str, str]) -> str:
    """``pip install -r`` compatible pin list."""
    return "".join(f"{name}=={version}\n" for name, version in packages.items())


def write_sidecar(artefact: Path, extra: Mapping[str, Any] | None = None) -> Path:
    """Write ``<artefact>.provenance.json``: its sha256, the code that wrote it and when.

    For data artefacts made outside a run directory (manifests, caches).
    """
    sidecar = artefact.with_name(artefact.name + ".provenance.json")
    payload = {
        "artefact": fingerprint(artefact),
        "created": now_utc(),
        "git": git_info(),
        **(extra or {}),
    }
    sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return sidecar
