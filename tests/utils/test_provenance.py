import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mrz.utils.provenance import (
    fingerprint,
    freeze,
    git_diff,
    git_info,
    installed_packages,
    sha256_file,
    write_sidecar,
)


def test_sha256_and_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    path.write_bytes(b"mrz" * 1000)
    assert sha256_file(path) == hashlib.sha256(b"mrz" * 1000).hexdigest()
    assert fingerprint(path) == {"path": str(path), "sha256": sha256_file(path), "bytes": 3000}
    assert fingerprint(tmp_path / "nope") == {"path": str(tmp_path / "nope"), "missing": True}


def test_installed_packages_and_freeze() -> None:
    packages = installed_packages()
    assert "pydantic" in {name.lower() for name in packages}
    assert list(packages) == sorted(packages, key=str.lower)
    assert freeze({"a": "1.0", "b": "2"}) == "a==1.0\nb==2\n"


def test_write_sidecar(tmp_path: Path) -> None:
    artefact = tmp_path / "x.jsonl"
    artefact.write_text("{}\n")
    sidecar = write_sidecar(artefact, {"records": 1})
    assert sidecar.name == "x.jsonl.provenance.json"
    payload = json.loads(sidecar.read_text())
    assert payload["artefact"]["sha256"] == sha256_file(artefact)
    assert (
        payload["records"] == 1 and {"sha", "dirty"} <= set(payload["git"]) and payload["created"]
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_info_and_diff_on_a_scratch_repository(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "f.txt").write_text("one\n")
    git("add", "f.txt")
    git("commit", "-q", "-m", "init")
    info = git_info(tmp_path)
    assert info["dirty"] is False and len(info["sha"]) == 40
    assert git_diff(tmp_path) == ""
    (tmp_path / "untracked.txt").write_text("ignored by the dirty flag\n")
    assert git_info(tmp_path)["dirty"] is False
    (tmp_path / "f.txt").write_text("two\n")
    assert git_info(tmp_path)["dirty"] is True
    assert "+two" in git_diff(tmp_path)
    # A directory inside the checkout (e.g. a bundle unpacked there) is not that repository.
    (tmp_path / "unpacked").mkdir()
    assert git_info(tmp_path / "unpacked") == {"sha": None, "dirty": None}


def test_git_info_outside_a_repository(tmp_path: Path) -> None:
    assert git_info(tmp_path / "missing") == {"sha": None, "dirty": None}
