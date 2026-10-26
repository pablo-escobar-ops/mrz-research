"""Build and verify the on-prem bundle: one zip with everything the company machine needs.

Contents (``mrz_onprem_<sha7>/``):

* the repository at the committed ``HEAD`` (``git archive``: code, configs, docs, tests,
  notebooks without outputs) - an uncommitted tree is refused, so the bundle always matches a
  commit;
* ``models/ocr_baseline.pt`` and ``models/detector_baseline.pt``: the deployed public-data
  checkpoints reduced to weights + config (no optimizer state);
* ``fonts/`` (optional): OCR-B, only needed for synthetic batches during fine-tuning;
* ``templates/private_dataset_template.csv``: the data contract, with an ICAO specimen row;
* ``README_ONPREM.md`` (= ``docs/PRIVATE_RUNBOOK.md``) and ``verify_bundle.py`` (standard
  library only, runs before anything is installed);
* ``BUNDLE_MANIFEST.json``: commit, model provenance and the sha256 of every file.
"""

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from mrz.utils.logging import get_logger
from mrz.utils.provenance import BUNDLE_MANIFEST, REPO_ROOT, git_info, now_utc, sha256_file

logger = get_logger(__name__)

MANIFEST = BUNDLE_MANIFEST
TEMPLATE_HEADER = "image_path,doc_id,mrz_line1,mrz_line2,mrz_line3,capture,mrz_quad\n"
# ICAO 9303 specimen (fictitious): shows the expected format, never real data.
TEMPLATE_ROW = (
    "passports/0001.jpg,DOC-0001,P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<,"
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10,,photo,\n"
)

VERIFY_SCRIPT = '''"""Verify this bundle against BUNDLE_MANIFEST.json (standard library only).

Usage, from the bundle root:  python verify_bundle.py
"""

import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
problems = []
for rel, expected in manifest["files"].items():
    path = root / rel
    if not path.is_file():
        problems.append(f"missing: {rel}")
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        problems.append(f"changed: {rel}")
print(f"{len(manifest['files'])} files checked, {len(problems)} problems")
for p in problems[:20]:
    print("  " + p)
sys.exit(1 if problems else 0)
'''


def strip_checkpoint(source: Path, target: Path, provenance: dict[str, Any]) -> None:
    """Copy a training checkpoint as ``{model, config, provenance}`` (no optimizer state)."""
    import torch

    from mrz.utils.checkpoint import load_checkpoint

    state = load_checkpoint(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": state["model"], "config": state["config"], "provenance": provenance}, target
    )


def _archive_head(repo: Path, dest: Path) -> None:
    """Extract ``git archive HEAD`` into ``dest``."""
    data = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=repo, capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(
            dest
        )


def build_bundle(
    out_dir: Path,
    models: dict[str, Path],
    fonts_dir: Path | None = None,
    repo: Path = REPO_ROOT,
    allow_dirty: bool = False,
) -> Path:
    """Build ``<out_dir>/mrz_onprem_<sha7>.zip``.

    Args:
        out_dir: Where the zip is written (e.g. Drive).
        models: ``{"ocr": best.pt, "detector": best.pt}`` training checkpoints.
        fonts_dir: Folder with the OCR-B files to include (optional).
        repo: Repository to package.
        allow_dirty: Package ``HEAD`` even if the working tree has uncommitted changes.

    Returns:
        Path of the zip.

    Raises:
        RuntimeError: if the tree is dirty (and not allowed) or the commit is unknown.
        KeyError: if ``models`` lacks ``ocr`` or ``detector``.
    """
    git = git_info(repo)
    if git["sha"] is None:
        raise RuntimeError(f"{repo} is not a git checkout")
    if git["dirty"] and not allow_dirty:
        raise RuntimeError("commit or discard local changes first: the bundle must match a commit")
    name = f"mrz_onprem_{git['sha'][:7]}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / name
        _archive_head(repo, root)
        model_info: dict[str, Any] = {}
        for key, target in (
            ("ocr", "models/ocr_baseline.pt"),
            ("detector", "models/detector_baseline.pt"),
        ):
            source = models[key]
            provenance = {
                "run": source.parent.parent.name,
                "file": source.name,
                "sha256": sha256_file(source),
            }
            strip_checkpoint(source, root / target, provenance)
            model_info[key] = {**provenance, "bundled_as": target}
        if fonts_dir is not None and fonts_dir.is_dir():
            for font in sorted(fonts_dir.iterdir()):
                if font.is_file():
                    (root / "fonts").mkdir(exist_ok=True)
                    shutil.copy2(font, root / "fonts" / font.name)
        (root / "templates").mkdir(exist_ok=True)
        (root / "templates" / "private_dataset_template.csv").write_text(
            TEMPLATE_HEADER + TEMPLATE_ROW, encoding="utf-8"
        )
        shutil.copy2(root / "docs" / "PRIVATE_RUNBOOK.md", root / "README_ONPREM.md")
        (root / "verify_bundle.py").write_text(VERIFY_SCRIPT, encoding="utf-8")
        files = {
            p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        manifest = {
            "bundle": name,
            "created": now_utc(),
            "git": git,
            "models": model_info,
            "files": files,
        }
        (root / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{name}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    zf.write(path, Path(name) / path.relative_to(root))
    logger.info(
        "bundle %s: %d files, %.1f MB", zip_path, len(files) + 1, zip_path.stat().st_size / 1e6
    )
    return zip_path


def verify_bundle(root: Path) -> list[str]:
    """Problems found when checking ``root`` against its manifest (empty: intact).

    Files created after unpacking (the work directory, the company data) are not checked.
    """
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        return [f"{MANIFEST} not found in {root}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for rel, expected in manifest["files"].items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"changed: {rel}")
    return problems
