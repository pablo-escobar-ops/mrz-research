"""Runtime helpers for notebooks running on a (remote) Colab VM, with local fallbacks.

Storage model on Colab:

* **Drive** (persistent, slow): ``/content/drive/MyDrive/<project>/{data,runs}``. Run
  directories and processed datasets live here so they survive VM resets.
* **VM disk** (ephemeral, fast): ``/content/data``. Processed data is copied here at session
  start for training I/O.

Outside Colab, paths come from ``MRZ_DATA_ROOT`` / ``MRZ_RUNS_ROOT`` or default to
``<repo>/data`` and ``<repo>/runs``.
"""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mrz.utils.logging import configure_logging, get_logger
from mrz.utils.progress import track
from mrz.utils.run import environment_info

logger = get_logger(__name__)

_DRIVE_MOUNT = Path("/content/drive")
_COLAB_LOCAL_DATA = Path("/content/data")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def is_colab() -> bool:
    """True when running on a Colab VM (also when driven remotely from a local editor)."""
    return "COLAB_RELEASE_TAG" in os.environ or (Path("/content").is_dir() and _has_colab_module())


def _has_colab_module() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Resolved storage locations for this session."""

    data_root: Path  # persistent processed/raw data
    runs_root: Path  # persistent run directories
    local_data_root: Path  # fast scratch copy of the data used for training

    def as_env(self) -> dict[str, str]:
        """Environment-variable form, exported so library code can resolve paths."""
        return {
            "MRZ_DATA_ROOT": str(self.data_root),
            "MRZ_RUNS_ROOT": str(self.runs_root),
            "MRZ_LOCAL_DATA_ROOT": str(self.local_data_root),
        }


def mount_drive() -> Path:
    """Mount Google Drive (no-op if already mounted) and return ``MyDrive``.

    When the notebook is driven from VS Code through the Colab extension, ``drive.mount`` may
    not be able to complete its browser auth flow. In that case, run the extension command
    "Colab: Mount Google Drive to Server..." once per VM session, then call this again.

    Raises:
        RuntimeError: when not on Colab, or when Drive could not be mounted.
    """
    if not is_colab():
        raise RuntimeError("Google Drive can only be mounted on a Colab runtime")
    my_drive = _DRIVE_MOUNT / "MyDrive"
    if my_drive.is_dir():
        return my_drive
    try:
        from google.colab import drive

        drive.mount(str(_DRIVE_MOUNT))
    except Exception as exc:  # google.colab raises assorted error types here
        raise RuntimeError(
            "Could not mount Google Drive. From VS Code, run the command "
            "'Colab: Mount Google Drive to Server...', execute the cell it inserts, then retry."
        ) from exc
    if not my_drive.is_dir():
        raise RuntimeError(f"Drive mount finished but {my_drive} does not exist")
    return my_drive


def resolve_paths(project_dir: str = "mrz", mount: bool = True) -> ProjectPaths:
    """Resolve and create the session's storage directories, and export them as env vars.

    Args:
        project_dir: Folder under ``MyDrive`` that holds this project's persistent data.
        mount: Mount Google Drive when on Colab. If False on Colab, everything is ephemeral.
    """
    if is_colab():
        base = mount_drive() / project_dir if mount else Path("/content") / project_dir
        paths = ProjectPaths(base / "data", base / "runs", _COLAB_LOCAL_DATA)
    else:
        data = Path(os.environ.get("MRZ_DATA_ROOT", _REPO_ROOT / "data"))
        runs = Path(os.environ.get("MRZ_RUNS_ROOT", _REPO_ROOT / "runs"))
        paths = ProjectPaths(data, runs, Path(os.environ.get("MRZ_LOCAL_DATA_ROOT", data)))

    for path in (paths.data_root, paths.runs_root, paths.local_data_root):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update(paths.as_env())
    configure_logging()
    logger.info("data=%s runs=%s local=%s", paths.data_root, paths.runs_root, paths.local_data_root)
    return paths


def stage_to_local(source: Path, destination: Path) -> Path:
    """Copy a dataset directory to fast local disk, skipping files already present with equal size.

    Returns:
        ``destination``.
    """
    copied = skipped = 0
    files = [p for p in source.rglob("*") if p.is_file()]
    for src in track(files, f"stage {source.name}", unit="file"):
        dst = destination / src.relative_to(source)
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    logger.info("staged %s -> %s (%d copied, %d up to date)", source, destination, copied, skipped)
    return destination


def show(image_bgr: Any, max_width: int = 1400, rgb: bool = False) -> None:
    """Display a BGR (or, with ``rgb=True``, RGB) image inline in a notebook (no matplotlib)."""
    import cv2
    from IPython.display import Image, display

    if rgb:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_RGB2BGR)

    if image_bgr.shape[1] > max_width:
        factor = max_width / image_bgr.shape[1]
        image_bgr = cv2.resize(image_bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode image for display")
    display(Image(data=encoded.tobytes()))


def environment_report() -> dict[str, Any]:
    """Environment summary for the top of a notebook: Python, packages, GPU, disk."""
    info = environment_info()
    info["colab"] = is_colab()
    usage = shutil.disk_usage("/content" if is_colab() else _REPO_ROOT)
    info["disk_free_gb"] = round(usage.free / 1e9, 1)
    return info
