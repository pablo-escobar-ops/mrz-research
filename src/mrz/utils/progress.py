"""Progress bars for long-running work (downloads, extraction, cache builds, training).

Every long-running function in ``mrz`` reports progress through these helpers, so bars look the
same everywhere and render as widgets in notebooks (``tqdm.auto``). Logging still records the
milestones; the bars only show liveness. Set ``MRZ_PROGRESS=0`` to disable them (e.g. in CI).
"""

import os
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")

_MIN_INTERVAL_S = 0.5


def _disabled() -> bool:
    return os.environ.get("MRZ_PROGRESS", "1") == "0"


def track(
    iterable: Iterable[T],
    desc: str,
    total: int | None = None,
    unit: str = "it",
    leave: bool = True,
) -> Iterator[T]:
    """Iterate over ``iterable`` while showing a progress bar."""
    yield from tqdm(
        iterable,
        desc=desc,
        total=total,
        unit=unit,
        leave=leave,
        mininterval=_MIN_INTERVAL_S,
        disable=_disabled(),
        dynamic_ncols=True,
    )


def bar(desc: str, total: float | None = None, unit: str = "it", leave: bool = True) -> "tqdm[Any]":
    """A manually updated progress bar; use it as a context manager and call ``update(n)``."""
    return tqdm(
        desc=desc,
        total=total,
        unit=unit,
        leave=leave,
        mininterval=_MIN_INTERVAL_S,
        disable=_disabled(),
        dynamic_ncols=True,
    )


def byte_bar(
    desc: str, total: int | None = None, leave: bool = True, enabled: bool = True
) -> "tqdm[Any]":
    """A progress bar for data transfers (shows MB/s). ``enabled=False`` makes it a no-op."""
    return tqdm(
        desc=desc,
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        leave=leave,
        mininterval=_MIN_INTERVAL_S,
        disable=_disabled() or not enabled,
        dynamic_ncols=True,
    )
