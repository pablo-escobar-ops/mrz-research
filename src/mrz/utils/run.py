"""Run directories: one per training/evaluation run, holding everything needed to reproduce it.

Layout::

    runs/<YYYYmmdd-HHMMSS>_<name>_<git-sha7>/
        config.resolved.yaml  env.json  git.json  train.log  tb/  checkpoints/  metrics.json
        sessions.jsonl         one line per start/resume: commit, dirty flag, all packages
        requirements.freeze.txt  latest session's packages (pip install -r)
        diffs/session-<n>.patch  uncommitted changes, if the code was dirty
        inputs.json            sha256 of every input file, per session

See docs/REPRODUCIBILITY.md for how these are used to reproduce or audit a result.
"""

import json
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mrz.utils.config import dump_config
from mrz.utils.logging import configure_logging, get_logger
from mrz.utils.provenance import (
    fingerprint,
    freeze,
    git_diff,
    git_info,
    installed_packages,
    now_utc,
)

__all__ = [
    "RunContext",
    "environment_info",
    "find_resumable_run",
    "git_info",
    "resolve_checkpoint",
    "start_run",
]

logger = get_logger(__name__)

_TRACKED_PACKAGES = (
    "mrz",
    "torch",
    "torchvision",
    "timm",
    "segmentation-models-pytorch",
    "albumentations",
    "numpy",
    "opencv-python-headless",
    "onnx",
    "onnxruntime",
)
_LAST_CHECKPOINT = Path("checkpoints") / "last.pt"
_SESSIONS = "sessions.jsonl"
_INPUTS = "inputs.json"


@dataclass(frozen=True, slots=True)
class RunContext:
    """Paths of an active run."""

    root: Path

    @property
    def run_id(self) -> str:
        """Directory name of the run."""
        return self.root.name

    @property
    def checkpoints(self) -> Path:
        """Directory for checkpoints."""
        return self.root / "checkpoints"

    @property
    def last_checkpoint(self) -> Path:
        """Path of the rolling resume checkpoint."""
        return self.root / _LAST_CHECKPOINT

    @property
    def best_checkpoint(self) -> Path:
        """Path of the best-on-validation checkpoint."""
        return self.checkpoints / "best.pt"

    @property
    def tensorboard(self) -> Path:
        """TensorBoard log directory."""
        return self.root / "tb"

    def write_json(self, name: str, payload: Any) -> Path:
        """Write ``payload`` as pretty JSON into the run directory."""
        path = self.root / name
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def sessions(self) -> list[dict[str, Any]]:
        """Every start/resume of this run, oldest first (``sessions.jsonl``)."""
        path = self.root / _SESSIONS
        if not path.is_file():
            return []
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def record_inputs(self, inputs: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
        """Fingerprint the files this session consumes and append them to ``inputs.json``.

        Each session (start or resume) adds one entry. If a resumed session sees different
        content for an input than the first session, a warning is logged: the run then mixes
        inputs, which its results must mention.

        Args:
            inputs: Name -> file (manifest, cache index, init checkpoint, font, ...).

        Returns:
            The fingerprints of this session.
        """
        prints = {name: fingerprint(path) for name, path in sorted(inputs.items())}
        path = self.root / _INPUTS
        history: list[dict[str, Any]] = (
            json.loads(path.read_text(encoding="utf-8"))["sessions"] if path.is_file() else []
        )
        if history:
            first = history[0]["inputs"]
            changed = [
                name
                for name, fp in prints.items()
                if name in first and first[name].get("sha256") != fp.get("sha256")
            ]
            if changed:
                logger.warning("inputs changed since this run started: %s", changed)
        history.append({"recorded": now_utc(), "session": len(self.sessions()), "inputs": prints})
        self.write_json(_INPUTS, {"sessions": history})
        return prints


def environment_info() -> dict[str, Any]:
    """Python, platform, package versions and accelerator details."""
    versions: dict[str, str | None] = {}
    for package in _TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
    }
    try:
        import torch
    except ImportError:
        return info
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def resolve_checkpoint(value: str, runs_root: Path) -> Path:
    """A checkpoint path, or ``best.pt`` of the latest run named ``value``.

    Raises:
        FileNotFoundError: if neither exists.
    """
    path = Path(value)
    if path.suffix:
        path = path if path.is_absolute() else runs_root / path
        if path.is_file():
            return path
        raise FileNotFoundError(path)
    runs = sorted(
        p for p in runs_root.glob(f"*_{value}_*") if (p / "checkpoints/best.pt").is_file()
    )
    if not runs:
        raise FileNotFoundError(f"no run named {value!r} with a best checkpoint in {runs_root}")
    return runs[-1] / "checkpoints" / "best.pt"


def find_resumable_run(runs_root: Path, name: str) -> RunContext | None:
    """Most recent run named ``name`` that has a resume checkpoint, if any."""
    candidates = sorted(
        (p for p in runs_root.glob(f"*_{name}_*") if (p / _LAST_CHECKPOINT).is_file()),
        key=lambda p: p.name,
    )
    return RunContext(candidates[-1]) if candidates else None


def start_run(
    runs_root: Path, name: str, config: BaseModel, resume: bool = True
) -> tuple[RunContext, bool]:
    """Create a run directory, or reopen the latest resumable run with the same name.

    Logging is redirected to ``<run>/train.log``. Every call (start or resume) records a
    session, so a run resumed under other code or packages stays traceable:

    * ``sessions.jsonl``: one line per session (time, resumed, git commit and dirty flag,
      Python, platform, accelerator, every installed package with its version);
    * ``requirements.freeze.txt``: the latest session's packages, ``pip install -r`` ready;
    * ``diffs/session-<n>.patch``: uncommitted changes, only if the code was dirty;
    * ``config.resolved.yaml``, ``env.json`` and ``git.json``: the latest session, as before.

    Input files are fingerprinted separately with ``RunContext.record_inputs``.

    Returns:
        The run context and whether it is a resumed run.
    """
    existing = find_resumable_run(runs_root, name) if resume else None
    if existing is not None:
        run, resumed = existing, True
    else:
        sha = (git_info()["sha"] or "nogit")[:7]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run, resumed = RunContext(runs_root / f"{stamp}_{name}_{sha}"), False
    run.checkpoints.mkdir(parents=True, exist_ok=True)

    configure_logging(log_file=run.root / "train.log")
    dump_config(config, run.root / "config.resolved.yaml")
    env, git, packages = environment_info(), git_info(), installed_packages()
    run.write_json("env.json", env)
    run.write_json("git.json", git)
    (run.root / "requirements.freeze.txt").write_text(freeze(packages), encoding="utf-8")
    session = len(run.sessions())
    patch = None
    if git["dirty"]:
        patch = Path("diffs") / f"session-{session}.patch"
        (run.root / "diffs").mkdir(exist_ok=True)
        (run.root / patch).write_text(git_diff(), encoding="utf-8")
        logger.warning("code has uncommitted changes; saved to %s", run.root / patch)
    entry = {
        "session": session,
        "started": now_utc(),
        "resumed": resumed,
        "git": git,
        "patch": None if patch is None else patch.as_posix(),
        "python": env["python"],
        "platform": env["platform"],
        "gpu": env.get("gpu"),
        "packages": packages,
    }
    with (run.root / _SESSIONS).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    logger.info("%s run %s (session %d)", "Resuming" if resumed else "Started", run.root, session)
    return run, resumed
