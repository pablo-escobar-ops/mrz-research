"""Package-wide logging setup. Use ``get_logger(__name__)`` in modules; never ``print``."""

import logging
import sys
from pathlib import Path

_ROOT = "mrz"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger in the ``mrz`` hierarchy."""
    return logging.getLogger(name if name.startswith(_ROOT) else f"{_ROOT}.{name}")


def configure_logging(level: int | str = logging.INFO, log_file: Path | None = None) -> None:
    """Configure the ``mrz`` root logger (stdout + optional file). Safe to call repeatedly.

    Calling it again replaces previous handlers, so a notebook can re-point logs to a new run
    directory without duplicating output.
    """
    root = logging.getLogger(_ROOT)
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    root.propagate = False
