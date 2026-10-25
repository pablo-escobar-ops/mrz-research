"""Latency measurement of models and of the single-image pipeline (the mobile path).

The paper does not measure latency or memory (its Sec. V); this is ours. Desktop / Colab CPU
numbers with ONNX Runtime at 1, 2 and 4 threads are a proxy until the on-device harness exists
(Phase 9): a recent phone's big core is roughly comparable to one desktop core. Colab's free
runtime has 2 vCPUs, so its 4-thread numbers are not meaningful.
"""

import gc
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from mrz.pipeline.pipeline import MrzPipeline, StageTimes
from mrz.utils.progress import bar


@dataclass(frozen=True, slots=True)
class Latency:
    """Wall-clock statistics of repeated calls, in milliseconds."""

    mean_ms: float
    p50_ms: float
    p90_ms: float
    min_ms: float
    n: int


def _stats(samples: Sequence[float]) -> Latency:
    ms = 1000 * np.asarray(samples)
    return Latency(
        mean_ms=float(ms.mean()),
        p50_ms=float(np.percentile(ms, 50)),
        p90_ms=float(np.percentile(ms, 90)),
        min_ms=float(ms.min()),
        n=len(ms),
    )


def measure(
    fn: Callable[[], object], warmup: int = 3, repeats: int = 20, desc: str = "latency"
) -> Latency:
    """Call ``fn`` ``warmup`` times untimed, then time ``repeats`` calls."""
    for _ in range(warmup):
        fn()
    samples = []
    gc_was_enabled = gc.isenabled()
    gc.disable()  # no collector pauses inside the timed calls
    try:
        with bar(desc, total=repeats, leave=False) as progress:
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                samples.append(time.perf_counter() - start)
                progress.update(1)
    finally:
        if gc_was_enabled:
            gc.enable()
    return _stats(samples)


def pipeline_latency(
    pipeline: MrzPipeline,
    images: Sequence[npt.NDArray[np.uint8]],
    warmup: int = 2,
    desc: str = "pipeline",
) -> tuple[Latency, dict[str, float], dict[str, float]]:
    """Single-image latency of the full pipeline over ``images`` (one call per image).

    Returns:
        End-to-end latency, mean milliseconds per stage, and the OCR work per image
        (``ocr_lines``, ``fallback_rate``).
    """
    for image in images[:warmup]:
        pipeline.read(image)
    times = StageTimes()
    samples = []
    with bar(desc, total=len(images), unit="img", leave=False) as progress:
        for image in images:
            start = time.perf_counter()
            pipeline.read(image, times)
            samples.append(time.perf_counter() - start)
            progress.update(1)
    work = {
        "ocr_lines": times.ocr_lines / max(1, times.images),
        "fallback_rate": times.fallbacks / max(1, times.images),
    }
    return _stats(samples), times.per_image_ms(), work


def cpu_info() -> dict[str, object]:
    """CPU count and model name (Linux), for the latency table's context."""
    info: dict[str, object] = {"logical_cpus": os.cpu_count()}
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info
