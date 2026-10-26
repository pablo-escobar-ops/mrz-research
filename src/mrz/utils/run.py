"""Run directories: one per training/evaluation run, holding everything needed to reproduce it.

Layout::

    runs/<YYYYmmdd-HHMMSS>_<name>_<git-sha7>/
        config.resolved.yaml  env.json  git.json  train.log  tb/  checkpoints/  metrics.json
"""

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mrz.utils.config import dump_config
from mrz.utils.logging import configure_logging, get_logger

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
_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/mrz/utils/run.py -> repository root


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


def git_info(repo: Path | None = None) -> dict[str, Any]:
    """Commit sha and dirty flag of the code that is running (None values outside git).

    Args:
        repo: Repository to inspect. Default: the checkout this package is imported from
            (``src/mrz/..``), not the working directory: on Colab the notebook runs in
            ``/content`` while the code lives in ``/content/mrz-research``. ``dirty`` only
            counts tracked files (an editable install adds untracked build metadata).
    """
    repo = repo or _REPO_ROOT

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"sha": _git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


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

    Logging is redirected to ``<run>/train.log``. The resolved config, environment and git
    state are (re)written so the directory always describes the code that last touched it.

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
    run.write_json("env.json", environment_info())
    run.write_json("git.json", git_info())
    logger.info("%s run %s", "Resuming" if resumed else "Started", run.root)
    return run, resumed
