"""``python -m mrz.private --config configs/private/onprem.yaml <step>`` (on the company machine).

Steps (``all`` runs them in order; each is idempotent or resumable):

=================  =========================================================================
``verify``         check the bundle's files against ``BUNDLE_MANIFEST.json`` (sha256)
``collect``        download labels (StorageGRID) and images (MinIO), write the dataset CSV;
                   needs credentials, so it is not part of ``all``
``annotate``       review tool in the browser (local only): MRZ corners and verified MRZ text
                   per image, saved to ``annotations`` and applied by ``intake``; not in ``all``
``env``            environment report (Python, packages, GPU, CPU, disk)
``intake``         validate the company CSV, split by document, take the fine-tuning subset
``prepare``        localize MRZ lines, build line-crop (and detector) caches
``finetune-ocr``   fine-tune the recognizer on the training subset (resumable)
``finetune-det``   fine-tune the detector, only if enough images have annotated MRZ corners
``benchmark``      baseline vs fine-tuned on the test documents (crops + end to end)
``export``         ONNX export of the fine-tuned models + PyTorch parity
``scan``           check ``report/`` for identifying content (run after every step anyway)
=================  =========================================================================

Layout under ``workdir``: ``onprem_only/`` (MRZ text, crops, runs, predictions: never transfer)
and ``report/`` (aggregates only, leak-scanned: the only thing to bring back).
"""

import argparse
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from mrz.private.annotator import AnnotateConfig
from mrz.private.benchmark import PrivateBenchmarkConfig
from mrz.private.collect import CollectConfig
from mrz.private.intake import IntakeConfig
from mrz.private.localize import LocalizeConfig
from mrz.utils.config import StrictModel, load_config
from mrz.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)
DEFAULT_CONFIG = Path("configs/private/onprem.yaml")


class ModelsConfig(StrictModel):
    """Shipped baseline checkpoints (public data only)."""

    ocr: Path
    detector: Path


class OnPremConfig(StrictModel):
    """``configs/private/onprem.yaml``."""

    dataset_csv: Path
    images_root: Path
    annotations: Path = Path("private_data/annotations.jsonl")  # reviews (annotate step)
    workdir: Path = Path("work")
    models: ModelsConfig
    fonts_dir: Path = Path("fonts")
    pipeline_config: Path = Path("configs/pipeline/benchmark.yaml")
    ocr_finetune_config: Path = Path("configs/private/ocr_finetune.yaml")
    detector_finetune_config: Path = Path("configs/private/det_finetune.yaml")
    detector_finetune_min_images: int = 200
    ocr_finetune_overrides: dict[str, Any] = Field(default_factory=dict)
    detector_finetune_overrides: dict[str, Any] = Field(default_factory=dict)
    intake: IntakeConfig = Field(default_factory=IntakeConfig)
    localize: LocalizeConfig = Field(default_factory=LocalizeConfig)
    benchmark: PrivateBenchmarkConfig = Field(default_factory=PrivateBenchmarkConfig)
    collect: CollectConfig = Field(default_factory=CollectConfig)
    annotate: AnnotateConfig = Field(default_factory=AnnotateConfig)


@dataclass(frozen=True, slots=True)
class Layout:
    """Paths under the work directory."""

    workdir: Path

    @property
    def onprem(self) -> Path:
        """Everything that must stay on the machine."""
        return self.workdir / "onprem_only"

    @property
    def report(self) -> Path:
        """Aggregates only: the transferable output."""
        return self.workdir / "report"

    @property
    def samples(self) -> Path:
        """Validated samples (MRZ text)."""
        return self.onprem / "samples.jsonl"

    @property
    def manifest(self) -> Path:
        """Manifest of the localized samples."""
        return self.onprem / "manifests" / "private.jsonl"

    @property
    def localization(self) -> Path:
        """Per-image localization details (blocks, baseline readings) for the gallery."""
        return self.onprem / "localization.jsonl"

    @property
    def crops_root(self) -> Path:
        """Line-crop caches."""
        return self.onprem / "crops"

    @property
    def det_root(self) -> Path:
        """Detector caches."""
        return self.onprem / "det_cache"

    @property
    def runs(self) -> Path:
        """Fine-tuning run directories."""
        return self.onprem / "runs"


# --- steps ------------------------------------------------------------------------------------


def step_verify(cfg: OnPremConfig, lay: Layout) -> None:
    """Bundle integrity (sha256 of every file against ``BUNDLE_MANIFEST.json``)."""
    from mrz.bundle import verify_bundle

    problems = verify_bundle(Path.cwd())
    write_report(cfg, lay, "verify", {"bundle_ok": not problems, "problems": problems})
    if problems:
        raise SystemExit(f"bundle verification failed: {problems[:5]}")


def step_env(cfg: OnPremConfig, lay: Layout) -> None:
    """Environment report."""
    from mrz.export.benchmark import cpu_info
    from mrz.utils.provenance import git_info
    from mrz.utils.run import environment_info

    lay.workdir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(lay.workdir)
    payload = {
        **environment_info(),
        "cpu": cpu_info(),
        "disk_free_gb": round(usage.free / 1e9, 1),
        "git": git_info(),
        "bundle": _bundle_info(),
    }
    write_report(cfg, lay, "env", payload)


def step_collect(cfg: OnPremConfig, lay: Layout) -> None:
    """Download labels (StorageGRID) and images (MinIO), write the dataset CSV.

    Credentials come from ``MRZ_STORAGEGRID_ACCESS_KEY`` / ``MRZ_STORAGEGRID_SECRET_KEY`` and
    ``MRZ_MINIO_ACCESS_KEY`` / ``MRZ_MINIO_SECRET_KEY`` (notebook 09 asks for them instead).
    """
    from mrz.private.collect import credentials_from_env

    labels_creds = credentials_from_env("MRZ_STORAGEGRID")
    images_creds = credentials_from_env("MRZ_MINIO")
    if labels_creds is None or images_creds is None:
        raise SystemExit("set MRZ_STORAGEGRID_* and MRZ_MINIO_* access/secret keys")
    write_report(cfg, lay, "collect", collect_dataset(cfg, labels_creds, images_creds))


def collect_dataset(
    cfg: OnPremConfig,
    labels_creds: Any,
    images_creds: Any,
    days: list[str] | None = None,
) -> dict[str, Any]:
    """All of ``mrz.private.collect``: labels, parsing, images, CSV. Returns the count report."""
    from mrz.private import collect

    c = cfg.collect
    labels_client = collect.make_client(c.labels.endpoint, labels_creds, c.workers)
    report: dict[str, Any] = {
        "labels_download": collect.download_labels(labels_client, c.labels, c.labels_dir, days)
    }
    labels, report["parsing"] = collect.parse_labels(collect.label_files(c.labels_dir))
    images_client = collect.make_client(c.images.endpoint, images_creds, c.workers)
    paths, report["images"] = collect.download_images(
        images_client, c.images, labels, cfg.images_root, c.workers
    )
    report["csv"] = collect.write_dataset_csv(labels, paths, cfg.dataset_csv, cfg.intake, c.capture)
    return report


def annotate_detector(cfg: OnPremConfig, lay: Layout) -> Path:
    """Detector checkpoint behind the review tool's proposals (``annotate.detector``).

    Raises:
        FileNotFoundError: if ``finetuned`` or a path is chosen and no such checkpoint exists.
    """
    from mrz.utils.run import resolve_checkpoint

    choice = cfg.annotate.detector
    if choice == "baseline":
        return cfg.models.detector
    if choice == "finetuned":
        found = _finetuned_detector(cfg, lay)
        if found is None:
            raise FileNotFoundError(
                "annotate.detector is 'finetuned' but the detector fine-tune has no best "
                f"checkpoint in {lay.runs}; run finetune-det or use 'baseline'"
            )
        return found
    return resolve_checkpoint(choice, lay.runs)


def step_annotate(cfg: OnPremConfig, lay: Layout) -> None:
    """Serve the review tool on this machine until Ctrl+C (``mrz.private.annotator``)."""
    from mrz.pipeline.bench import BenchmarkConfig
    from mrz.private.annotations import AnnotationStore
    from mrz.private.annotator import Annotator, serve
    from mrz.private.intake import read_rows

    app = Annotator(
        read_rows(cfg.dataset_csv),
        cfg.images_root,
        AnnotationStore(cfg.annotations),
        cfg.intake,
        load_config(cfg.pipeline_config, BenchmarkConfig).pipeline,
        cfg.annotate,
        cfg.detector_finetune_min_images,
    )
    if cfg.annotate.models:
        detector = annotate_detector(cfg, lay)
        logger.info("review tool: proposals from detector %s", detector.name)
        app.load_models(lambda: _pipeline(cfg, detector, cfg.models.ocr))
    serve(app, cfg.annotate)


def step_intake(cfg: OnPremConfig, lay: Layout) -> None:
    """Validate the CSV, split by document, write the on-prem sample list."""
    from mrz.private.intake import intake, write_samples

    result = intake(cfg.dataset_csv, cfg.images_root, cfg.intake, cfg.annotations)
    write_samples(result.samples, lay.samples)
    write_report(cfg, lay, "intake", result.report)


def _pipeline(cfg: OnPremConfig, detector: Path, recognizer: Path, decoder: Any = None) -> Any:
    from mrz.pipeline.bench import BenchmarkConfig
    from mrz.pipeline.pipeline import MrzPipeline
    from mrz.pipeline.torch_backend import load_torch_detector, load_torch_recognizer

    pipeline_cfg = load_config(cfg.pipeline_config, BenchmarkConfig).pipeline
    return MrzPipeline(
        load_torch_detector(detector), load_torch_recognizer(recognizer), pipeline_cfg, decoder
    )


def step_prepare(cfg: OnPremConfig, lay: Layout) -> None:
    """Localize lines with the baselines; build crop (and detector) caches."""
    from mrz.data.manifest import write_manifest
    from mrz.detect.cache import build_det_cache
    from mrz.ocr.crops import build_crop_cache
    from mrz.private.intake import read_samples
    from mrz.private.localize import (
        crop_records,
        detector_records,
        localize,
        write_localization,
    )
    from mrz.utils.provenance import write_sidecar

    samples = [s for s in read_samples(lay.samples) if s.split != "unassigned"]
    with _pipeline(cfg, cfg.models.detector, cfg.models.ocr) as pipeline:
        items, report = localize(samples, cfg.images_root, pipeline, cfg.localize)
    write_manifest([i.record for i in items], lay.manifest)
    write_localization(items, lay.localization)
    write_sidecar(lay.manifest, {"records": len(items)})
    crops = build_crop_cache(crop_records(items), cfg.images_root, lay.crops_root / "private")
    report["line_crops"] = len(crops)
    det = [r for r in detector_records(items) if r.split in ("train", "val")]
    report["detector_annotated_train_val"] = len(det)
    if len(det) >= cfg.detector_finetune_min_images:
        build_det_cache(det, cfg.images_root, lay.det_root / "private")
        report["detector_cache"] = "built"
    else:
        report["detector_cache"] = (
            f"skipped: {len(det)} annotated train/val images < {cfg.detector_finetune_min_images}"
        )
    write_report(cfg, lay, "prepare", report)


def _run_name(base: str, cfg: OnPremConfig) -> str:
    """Fine-tune run name tagged with the data selection.

    Runs resume by name, so another ``finetune_subset`` or seed must start its own run instead
    of reopening (and reporting) the previous one.
    """
    i = cfg.intake
    subset = f"{i.finetune_subset:g}".replace(".", "p")  # a dot would read as a file suffix
    return f"{base}_subset{subset}_seeds{i.split_seed}-{i.subset_seed}"


def step_finetune_ocr(cfg: OnPremConfig, lay: Layout) -> None:
    """Fine-tune the recognizer from the shipped baseline (resumable)."""
    from mrz.ocr import train as ocr_train

    overrides = {"init.checkpoint": str(cfg.models.ocr.resolve()), **cfg.ocr_finetune_overrides}
    train_cfg = load_config(cfg.ocr_finetune_config, ocr_train.OcrTrainConfig, overrides)
    train_cfg = train_cfg.model_copy(update={"name": _run_name(train_cfg.name, cfg)})
    paths = ocr_train.TrainPaths(
        runs_root=lay.runs,
        crops_root=lay.crops_root,
        fonts_dir=cfg.fonts_dir.resolve(),
        weights_dir=lay.onprem / "weights",
    )
    run = ocr_train.train(train_cfg, paths)
    metrics = json.loads((run.root / "metrics.json").read_text(encoding="utf-8"))
    write_report(cfg, lay, "finetune_ocr", {"run": run.run_id, "config": train_cfg.name, **metrics})


def step_finetune_det(cfg: OnPremConfig, lay: Layout) -> None:
    """Fine-tune the detector, only if the detector cache could be built."""
    if not (lay.det_root / "private" / "index.jsonl").is_file():
        write_report(cfg, lay, "finetune_det", {"skipped": "not enough annotated MRZ corners"})
        return
    from mrz.detect import train as det_train

    overrides = {
        "init_checkpoint": str(cfg.models.detector.resolve()),
        **cfg.detector_finetune_overrides,
    }
    train_cfg = load_config(cfg.detector_finetune_config, det_train.DetTrainConfig, overrides)
    train_cfg = train_cfg.model_copy(update={"name": _run_name(train_cfg.name, cfg)})
    run = det_train.train(
        train_cfg, det_train.DetTrainPaths(runs_root=lay.runs, cache_root=lay.det_root)
    )
    metrics = json.loads((run.root / "metrics.json").read_text(encoding="utf-8"))
    write_report(cfg, lay, "finetune_det", {"run": run.run_id, "config": train_cfg.name, **metrics})


def _finetuned_detector(cfg: OnPremConfig, lay: Layout) -> Path | None:
    """Best checkpoint of this run's detector fine-tune, or None if there is none."""
    from mrz.detect import train as det_train
    from mrz.utils.run import resolve_checkpoint

    det_name = _run_name(
        load_config(cfg.detector_finetune_config, det_train.DetTrainConfig).name, cfg
    )
    try:
        return resolve_checkpoint(det_name, lay.runs)
    except FileNotFoundError:
        return None


def _finetuned(cfg: OnPremConfig, lay: Layout) -> tuple[Path, Path]:
    """Best fine-tuned (recognizer, detector); the detector falls back to the baseline."""
    from mrz.ocr import train as ocr_train
    from mrz.utils.run import resolve_checkpoint

    ocr_name = _run_name(load_config(cfg.ocr_finetune_config, ocr_train.OcrTrainConfig).name, cfg)
    ocr = resolve_checkpoint(ocr_name, lay.runs)
    return ocr, _finetuned_detector(cfg, lay) or cfg.models.detector


def finetune_runs(cfg: OnPremConfig, lay: Layout) -> dict[str, Path | None]:
    """Latest run directory of each fine-tune (``ocr``, ``detector``), finished or not."""
    from mrz.detect import train as det_train
    from mrz.ocr import train as ocr_train

    names = {
        "ocr": load_config(cfg.ocr_finetune_config, ocr_train.OcrTrainConfig).name,
        "detector": load_config(cfg.detector_finetune_config, det_train.DetTrainConfig).name,
    }
    out: dict[str, Path | None] = {}
    for key, base in names.items():
        name = _run_name(base, cfg)
        runs = sorted(p for p in lay.runs.glob(f"*_{name}_*") if p.is_dir())
        out[key] = runs[-1] if runs else None
    return out


def step_benchmark(cfg: OnPremConfig, lay: Layout) -> None:
    """Baseline vs fine-tuned on the test documents (aggregates only)."""
    from mrz.data.manifest import read_manifest
    from mrz.pipeline.bench import BenchmarkConfig
    from mrz.private.benchmark import e2e_benchmark, markdown, ocr_benchmark
    from mrz.private.report import write_text

    ft_ocr, ft_det = _finetuned(cfg, lay)
    bench = cfg.benchmark
    report: dict[str, Any] = {
        "models": {
            "baseline": {"ocr": cfg.models.ocr.name, "detector": cfg.models.detector.name},
            "finetuned": {"ocr": ft_ocr.parent.parent.name, "detector": ft_det.parent.parent.name},
        },
        "ocr": ocr_benchmark(
            {"baseline": cfg.models.ocr, "finetuned": ft_ocr}, lay.crops_root / "private", bench
        ),
    }
    if bench.end_to_end:
        systems = {
            "baseline": (cfg.models.detector, cfg.models.ocr, False),
            "finetuned": (ft_det, ft_ocr, False),
        }
        if bench.regex_bias:
            systems["finetuned+regex"] = (ft_det, ft_ocr, True)
        pipeline_cfg = load_config(cfg.pipeline_config, BenchmarkConfig).pipeline
        report["end_to_end"] = e2e_benchmark(
            read_manifest(lay.manifest),
            cfg.images_root,
            systems,
            pipeline_cfg,
            bench,
            lay.onprem / "predictions",
        )
    write_text(lay.report, "benchmark.md", markdown(report))
    write_report(cfg, lay, "benchmark", report)


def step_export(cfg: OnPremConfig, lay: Layout) -> None:
    """ONNX export of the fine-tuned models + parity on test line crops.

    Skipped (and reported) without the ``export`` extra: onnx can fail to install from an
    internal package index that has it only as source (docs/PRIVATE_RUNBOOK.md section 7).
    """
    import importlib.util

    missing = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
    if missing:
        logger.warning("export skipped: %s not installed (pip extra `export`)", missing)
        write_report(cfg, lay, "export", {"skipped": f"not installed: {', '.join(missing)}"})
        return
    from mrz.export import onnx as onnx_export
    from mrz.export.parity import recognizer_parity
    from mrz.ocr.crops import read_index, select_crops
    from mrz.ocr.data import CropDataset
    from mrz.ocr.preprocess import to_input
    from mrz.pipeline.backends import OrtDetector, OrtRecognizer
    from mrz.pipeline.torch_backend import load_torch_detector, load_torch_recognizer

    ft_ocr, ft_det = _finetuned(cfg, lay)
    out = lay.onprem / "onnx"
    rec = load_torch_recognizer(ft_ocr, amp=False)
    ocr_path = onnx_export.export_recognizer(rec, out / "ocr_finetuned.onnx")
    det = load_torch_detector(ft_det, amp=False)
    det_path = onnx_export.export_detector(det, out / "detector.onnx")
    crops = select_crops(read_index(lay.crops_root / "private"), splits=["test"])[:32]
    payload: dict[str, Any] = {
        "ocr_onnx_mb": round(onnx_export.file_size_mb(ocr_path), 2),
        "detector_onnx_mb": round(onnx_export.file_size_mb(det_path), 2),
        "detector_onnx_input": OrtDetector(det_path, providers=["CPUExecutionProvider"]).input_size,
    }
    if crops:
        import numpy as np

        from mrz.ocr.bias_eval import load_recognizer

        _, spec, window = load_recognizer(ft_ocr)
        dataset = CropDataset(crops, {"private": lay.crops_root / "private"}, None, window, spec)

        lines = np.stack([to_input(dataset.load(i), rec.spec) for i in range(len(crops))])
        ort = OrtRecognizer(ocr_path, providers=["CPUExecutionProvider"])
        parity = recognizer_parity(rec, ort, lines)
        payload["ocr_parity"] = {
            "lines": parity.n,
            "max_abs_diff": parity.max_abs_diff,
            "agreement": parity.agreement,
        }
    write_report(cfg, lay, "export", payload)


def step_scan(cfg: OnPremConfig, lay: Layout) -> None:
    """Fail if ``report/`` contains identifying content."""
    from mrz.private.report import assert_no_leaks

    n = assert_no_leaks(lay.report, cfg.dataset_csv)
    logger.info("leak scan passed: %d report files contain no identifying content", n)


STEPS: dict[str, Callable[[OnPremConfig, Layout], None]] = {
    "verify": step_verify,
    "collect": step_collect,
    "annotate": step_annotate,
    "env": step_env,
    "intake": step_intake,
    "prepare": step_prepare,
    "finetune-ocr": step_finetune_ocr,
    "finetune-det": step_finetune_det,
    "benchmark": step_benchmark,
    "export": step_export,
    "scan": step_scan,
}
ALL = ("env", "intake", "prepare", "finetune-ocr", "finetune-det", "benchmark", "export", "scan")


# --- helpers ------------------------------------------------------------------------------------


def write_report(cfg: OnPremConfig, lay: Layout, name: str, payload: Any) -> None:
    """Write an aggregate report file, then leak-scan the whole report directory."""
    from mrz.private.report import write_json

    write_json(lay.report, name, payload)
    if cfg.dataset_csv.is_file():
        step_scan(cfg, lay)


def _bundle_info() -> dict[str, Any] | None:
    manifest = Path.cwd() / "BUNDLE_MANIFEST.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {k: data.get(k) for k in ("bundle", "created", "git", "models")}


def bundle_root(start: Path | None = None) -> Path:
    """The bundle (or repository) root at or above ``start``: relative config paths start there.

    Raises:
        FileNotFoundError: if no parent holds ``BUNDLE_MANIFEST.json`` or ``pyproject.toml``.
    """
    start = (start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / "BUNDLE_MANIFEST.json").is_file() or (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError(f"no bundle root at or above {start}")


def open_workflow(
    config: Path = DEFAULT_CONFIG, overrides: dict[str, Any] | None = None
) -> tuple[OnPremConfig, Layout]:
    """Load the config (relative to the current directory), set up logging and seeds.

    Args:
        config: ``configs/private/onprem.yaml`` or a copy of it.
        overrides: Dotted keys, e.g. ``{"intake.finetune_subset": 0.25}`` (notebook 09).
    """
    from mrz.utils.seed import seed_everything

    cfg = load_config(config, OnPremConfig, overrides)
    lay = Layout(cfg.workdir)
    lay.onprem.mkdir(parents=True, exist_ok=True)
    configure_logging(log_file=lay.onprem / "onprem.log")
    seed_everything(0)
    return cfg, lay


def run_step(step: str, cfg: OnPremConfig, lay: Layout) -> None:
    """Run one workflow step (``STEPS``) by name."""
    logger.info("=== step %s", step)
    STEPS[step](cfg, lay)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m mrz.private", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("step", choices=[*STEPS, "all"])
    args = parser.parse_args(argv)
    cfg, lay = open_workflow(args.config)
    for step in ALL if args.step == "all" else (args.step,):
        run_step(step, cfg, lay)
    return 0


if __name__ == "__main__":
    sys.exit(main())
