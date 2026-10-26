"""Benchmark of the final inference pipelines (notebook 06; Phases 8 and 9).

For each detector candidate the notebook measures, on the Exp-2 test sets:

1. **Accuracy** of the end-to-end pipeline (PyTorch, GPU), against the paper's Table IV.
2. **Statistics** for the detector choice: paired Wilcoxon + Benjamini-Hochberg.
3. **Ablations** of the candidate rule (quad only, paper rule, + 180-degree retry).
4. **Export**: ONNX models, PyTorch <-> ONNX Runtime parity on real inputs, INT8 variants.
5. **INT8 accuracy** on a document-stratified subset (ONNX Runtime, CPU).
6. **Latency** on CPU (ONNX Runtime, the mobile proxy) per model and per pipeline stage.

This module holds the configuration and the glue; the notebook only calls it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from pydantic import Field

from mrz.data.manifest import e2e_usable, read_manifest
from mrz.data.schema import ManifestRecord
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.evaluate import E2EResult
from mrz.utils.config import StrictModel

_NAN = float("nan")


class BenchmarkConfig(StrictModel):
    """``configs/pipeline/benchmark.yaml``."""

    name: str = "bench_pipeline"
    seed: int = 0
    ocr_run: str = "ocr_svtrv2_t_stage2_midv2020"  # run name or checkpoint path
    detector_runs: dict[str, str] = Field(
        default_factory=lambda: {"dinov2_s": "det_dinov2_s", "mnv3_unet": "det_mnv3_unet"}
    )
    datasets: tuple[str, ...] = ("midv500", "midvlait")
    pipeline: PipelineConfig = PipelineConfig()
    batch_size: int = 8  # images per pipeline call on the GPU
    io_workers: int = 2  # JPEG decoding threads (Colab: 2 vCPUs)
    cpu_subset_stride: int = 10  # every n-th test image for the CPU (ONNX Runtime) runs
    parity_images: int = 16
    latency_images: int = 12
    latency_threads: tuple[int, ...] = (1, 2)
    latency_repeats: int = 10
    opset: int = 17


def load_test_records(manifests_dir: Path, name: str, stride: int = 1) -> list[ManifestRecord]:
    """E2E-usable records of a test set (every ``stride``-th, in manifest order).

    Manifests are ordered by document and frame, so a stride keeps every document.
    """
    records = [r for r in read_manifest(manifests_dir / f"{name}.jsonl") if e2e_usable(r)]
    return records[::stride]


def benchmark_inputs(
    checkpoints: Mapping[str, Path], manifests_dir: Path, datasets: Sequence[str]
) -> dict[str, Path]:
    """Files a benchmark run consumes, for ``RunContext.record_inputs``.

    The model checkpoints, and each test manifest with its provenance sidecar (which pins the
    code that built it).
    """
    inputs = {f"checkpoint/{key}": path for key, path in checkpoints.items()}
    for name in datasets:
        for suffix in (".jsonl", ".jsonl.provenance.json"):
            inputs[f"manifest/{name}{suffix}"] = manifests_dir / f"{name}{suffix}"
    return inputs


def ablation_configs(base: PipelineConfig) -> dict[str, PipelineConfig]:
    """Candidate-rule variants around ``base`` (``default`` is ``base`` itself).

    * ``paper``: the paper's rule only (quad, rotated box if the checks fail; no retries).
    * ``quad_only``: ``base`` without the rotated-box fallback.
    * ``default``: ``base`` (paper rule + line-count retry).
    * ``default_rotate_180``: ``base`` + the final upside-down retry.
    """
    return {
        "paper": base.model_copy(
            update={"rotated_fallback": True, "line_count_retry": False, "try_rotate_180": False}
        ),
        "quad_only": base.model_copy(update={"rotated_fallback": False, "try_rotate_180": False}),
        "default": base,
        "default_rotate_180": base.model_copy(update={"try_rotate_180": True}),
    }


def result_row(result: E2EResult, **labels: str) -> dict[str, float | str]:
    """One flat table row (percentages) of an E2E result, with the given labels first."""
    head = result.headline()
    row: dict[str, float | str] = dict(labels)
    row.update(
        {
            "images": result.metrics.n_documents,
            "full_mrz": round(100 * head["full_mrz_accuracy"], 2),
            "line_acc": round(100 * head["line_accuracy"], 2),
            "cer": round(100 * head["cer"], 3),
            "corpus_cer": round(100 * result.metrics.cer, 3),
            "pcr": round(100 * result.metrics.pcr, 2),
            "detection_quality": round(100 * result.detection_quality, 2),
            "valid_checks": round(100 * result.outcomes["valid_rate"], 2),
            # NaN: not timed (e.g. a re-scored subset of an earlier run).
            "fallback": round(100 * result.outcomes.get("fallback_rate", _NAN), 2),
            "line_retry": round(100 * result.outcomes.get("line_retry_rate", _NAN), 2),
            "line_retry_kept": round(100 * result.outcomes["used_line_count_retry"], 2),
            "ocr_lines_per_image": round(result.outcomes.get("ocr_lines_per_image", _NAN), 2),
            "ms_per_image": round(result.timing.get("wall", _NAN), 1),
        }
    )
    return row


def timing_row(result: E2EResult, **labels: str) -> dict[str, float | str]:
    """Per-stage milliseconds per image of an E2E run."""
    row: dict[str, float | str] = dict(labels)
    row.update({k: round(v, 2) for k, v in result.timing.items()})
    return row


def flatten(rows: Sequence[object]) -> list[dict[str, object]]:
    """Dataclass instances as dicts (for ``pandas.DataFrame``)."""
    return [asdict(r) for r in rows]  # type: ignore[call-overload]
