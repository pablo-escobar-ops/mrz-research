"""SVTRv2-CTC training (paper, Sec. II-C: pretrained -> Syn-MRZ -> MIDV-2020, AdamW).

One function, ``train``, runs one stage from a YAML config (``configs/ocr/*.yaml``):

* initialisation: OpenOCR pretrained weights (stage 1) or the best checkpoint of the previous
  stage (stage 2);
* step-based loop (the synthetic stream is endless) with AMP fp16, gradient accumulation,
  gradient clipping and OneCycle cosine LR;
* batches are drawn from Syn-MRZ with probability ``data.synth_fraction`` and from cached real
  crops otherwise;
* periodic validation on real crops; ``best.pt`` by line accuracy on the first validation set;
  ``last.pt`` (full state) for resuming after a Colab disconnect;
* optional early stopping (``patience``): the stage ends after that many validations without a
  new best. A stopped stage stays stopped when it is resumed;
* a run only resumes with the schedule it was started with (steps, batch, optimizer): changing
  them mid-run would silently mix two LR schedules, so it raises and asks for a new run;
* throughput logging: steps/s and the share of wall time spent waiting for batches
  (``perf/*`` in TensorBoard, ``data`` on the progress bar). A high data share means the CPU
  workers, not the GPU, limit the speed.

Unspecified in the paper (all NOT IN PAPER): batch size, LR, schedule, step counts,
augmentation, synthetic/real mixing.
"""

import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import Field
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mrz.ocr import crops as crop_cache
from mrz.ocr.augment import CropAugConfig, WindowConfig
from mrz.ocr.codec import CtcCodec
from mrz.ocr.data import Batch, Collate, CropDataset, SynthDataset, worker_init
from mrz.ocr.evaluate import evaluate_crops, write_predictions
from mrz.ocr.model import MrzRecognizer, OcrModelConfig, build_model, load_pretrained
from mrz.ocr.preprocess import OcrInputSpec
from mrz.ocr.pretrained import ensure_openocr_checkpoint
from mrz.synth.fonts import ensure_ocrb
from mrz.synth.generator import SynthConfig
from mrz.utils.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from mrz.utils.config import StrictModel
from mrz.utils.device import get_device
from mrz.utils.logging import get_logger
from mrz.utils.progress import bar
from mrz.utils.run import RunContext, resolve_checkpoint, start_run
from mrz.utils.seed import seed_everything
from mrz.utils.training import infinite, param_groups

logger = get_logger(__name__)


class InitConfig(StrictModel):
    """Where the weights of a stage come from (exactly one source)."""

    openocr: bool = False  # OpenOCR pretrained weights for ``model.variant``
    # A previous stage: a best.pt path, or a run name (latest run of that name is used).
    checkpoint: str | None = None


class CropSource(StrictModel):
    """A slice of a crop cache."""

    dataset: str
    splits: tuple[str, ...] | None = None  # None: all splits
    clip_frame_stride: int = 1  # near-duplicate video-frame sub-sampling (NOT IN PAPER)
    max_samples: int | None = None  # deterministic random subset (e.g. faster validation)


class OcrDataConfig(StrictModel):
    """Training and validation data."""

    synth_fraction: float = Field(1.0, ge=0.0, le=1.0)  # share of batches from Syn-MRZ
    synth: SynthConfig = SynthConfig()
    train: tuple[CropSource, ...] = ()
    val: tuple[CropSource, ...] = ()
    augment: CropAugConfig = CropAugConfig()
    eval_window: WindowConfig = WindowConfig()
    synth_workers: int = 2
    real_workers: int = 2


class OptimConfig(StrictModel):
    """AdamW + OneCycle (cosine) as in OpenOCR's SVTRv2 recipe."""

    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_fraction: float = 0.075  # OneCycle pct_start (OpenOCR: 1.5 of 20 epochs)
    grad_clip: float = 5.0


class OcrTrainConfig(StrictModel):
    """One OCR training stage (``configs/ocr/*.yaml``)."""

    name: str
    seed: int = 0
    model: OcrModelConfig = OcrModelConfig()
    input_height: int = 48
    input_width: int = 1024
    init: InitConfig = InitConfig()
    data: OcrDataConfig = OcrDataConfig()
    optim: OptimConfig = OptimConfig()
    batch_size: int = 64
    grad_accum: int = 1
    max_steps: int = 20_000
    eval_every: int = 1_000
    patience: int | None = None  # validations without a new best before stopping (None: never)
    checkpoint_every: int = 500
    log_every: int = 50
    eval_batch_size: int = 128
    amp: bool = True


@dataclass(frozen=True, slots=True)
class TrainPaths:
    """Filesystem roots used by training (from ``mrz.colab.resolve_paths`` on Colab).

    Attributes:
        runs_root: Run directories (Drive).
        crops_root: Crop caches, one subdirectory per dataset (local VM disk).
        fonts_dir: OCR-B font cache.
        weights_dir: Pretrained-weights cache (Drive).
    """

    runs_root: Path
    crops_root: Path
    fonts_dir: Path
    weights_dir: Path


def _crop_dataset(
    sources: tuple[CropSource, ...],
    paths: TrainPaths,
    spec: OcrInputSpec,
    seed: int,
    augment: CropAugConfig | None,
    window: WindowConfig,
) -> CropDataset:
    selected: list[crop_cache.LineCrop] = []
    cache_dirs: dict[str, Path] = {}
    for source in sources:
        cache_dir = paths.crops_root / source.dataset
        cache_dirs[source.dataset] = cache_dir
        rows = crop_cache.select_crops(
            crop_cache.read_index(cache_dir),
            splits=source.splits,  # type: ignore[arg-type]
            clip_frame_stride=source.clip_frame_stride,
        )
        if source.max_samples is not None and len(rows) > source.max_samples:
            keep = np.random.default_rng(seed).choice(len(rows), source.max_samples, replace=False)
            rows = [rows[i] for i in sorted(keep)]
        logger.info("%s %s: %d line crops", source.dataset, source.splits or "all", len(rows))
        selected.extend(rows)
    return CropDataset(selected, cache_dirs, augment, window, spec)


def _batches(cfg: OcrTrainConfig, paths: TrainPaths, codec: CtcCodec) -> Iterator[Batch]:
    """Endless training batches, mixing Syn-MRZ and real crops per ``synth_fraction``."""
    spec = OcrInputSpec(cfg.input_height, cfg.input_width)
    collate = Collate(codec)
    streams: list[Iterator[Batch]] = []
    weights: list[float] = []
    if cfg.data.synth_fraction > 0:
        fonts = ensure_ocrb(paths.fonts_dir)
        synth = SynthDataset(fonts, cfg.data.synth, spec)
        loader = DataLoader(
            synth,
            batch_size=cfg.batch_size,
            num_workers=cfg.data.synth_workers,
            collate_fn=collate,
            worker_init_fn=worker_init,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.data.synth_workers > 0,
            prefetch_factor=4 if cfg.data.synth_workers > 0 else None,
        )
        streams.append(iter(loader))
        weights.append(cfg.data.synth_fraction)
    if cfg.data.synth_fraction < 1:
        if not cfg.data.train:
            raise ValueError("synth_fraction < 1 requires data.train crop sources")
        real = _crop_dataset(
            cfg.data.train, paths, spec, cfg.seed, cfg.data.augment, cfg.data.eval_window
        )
        loader = DataLoader(
            real,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.data.real_workers,
            collate_fn=collate,
            worker_init_fn=worker_init,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.data.real_workers > 0,
        )
        streams.append(infinite(loader))
        weights.append(1 - cfg.data.synth_fraction)
    rng = np.random.default_rng(cfg.seed)
    probs = np.asarray(weights) / sum(weights)
    while True:
        yield next(streams[int(rng.choice(len(streams), p=probs))])


_SCHEDULE_KEYS = ("max_steps", "batch_size", "grad_accum", "optim")


def _check_same_schedule(saved: dict[str, Any], cfg: OcrTrainConfig) -> None:
    """Raise if a resumed run's optimisation schedule differs from ``cfg``.

    Raises:
        ValueError: naming the changed settings.
    """
    current = cfg.model_dump(mode="json")
    changed = [key for key in _SCHEDULE_KEYS if saved.get(key) != current[key]]
    if changed:
        raise ValueError(
            f"run {cfg.name!r} was started with different {changed}; finish it with the old "
            "config, or start a new run with train(cfg, paths, resume=False)"
        )


def _initialise(model: MrzRecognizer, cfg: OcrTrainConfig, paths: TrainPaths) -> None:
    if cfg.init.openocr == (cfg.init.checkpoint is not None):
        raise ValueError("set exactly one of init.openocr and init.checkpoint")
    if cfg.init.openocr:
        load_pretrained(model, ensure_openocr_checkpoint(cfg.model.variant, paths.weights_dir))
    else:
        assert cfg.init.checkpoint is not None
        source = resolve_checkpoint(cfg.init.checkpoint, paths.runs_root)
        model.load_state_dict(load_checkpoint(source)["model"])
        logger.info("initialised from %s", source)


def training_inputs(cfg: OcrTrainConfig, paths: TrainPaths) -> dict[str, Path]:
    """Files a training session consumes, for ``RunContext.record_inputs``.

    Crop-cache indexes (with their build provenance and config), the initial weights and, when
    Syn-MRZ batches are drawn, the OCR-B fonts.
    """
    inputs: dict[str, Path] = {}
    for source in (*cfg.data.train, *cfg.data.val):
        cache_dir = paths.crops_root / source.dataset
        inputs[f"crops/{source.dataset}/index.jsonl"] = cache_dir / "index.jsonl"
        inputs[f"crops/{source.dataset}/index.jsonl.provenance.json"] = (
            cache_dir / "index.jsonl.provenance.json"
        )
        inputs[f"crops/{source.dataset}/cache.json"] = cache_dir / "cache.json"
    if cfg.init.openocr:
        inputs["init/openocr"] = paths.weights_dir / f"svtrv2_{cfg.model.variant}" / "best.pth"
    elif cfg.init.checkpoint is not None:
        inputs["init/checkpoint"] = resolve_checkpoint(cfg.init.checkpoint, paths.runs_root)
    if cfg.data.synth_fraction > 0:
        for font in ensure_ocrb(paths.fonts_dir):
            inputs[f"fonts/{font.name}"] = font
    return inputs


def initial_model(cfg: OcrTrainConfig, paths: TrainPaths) -> MrzRecognizer:
    """The model a stage starts from (its step 0), e.g. for a zero-shot test evaluation."""
    model = build_model(cfg.model, CtcCodec())
    _initialise(model, cfg, paths)
    return model


def train(cfg: OcrTrainConfig, paths: TrainPaths, resume: bool = True) -> RunContext:
    """Run (or resume) one OCR training stage. Returns the run directory."""
    seed_everything(cfg.seed)
    run, resumed = start_run(paths.runs_root, cfg.name, cfg, resume=resume)
    device = get_device()
    torch.backends.cudnn.benchmark = True  # fixed input size: autotune the conv kernels once
    codec = CtcCodec()
    spec = OcrInputSpec(cfg.input_height, cfg.input_width)

    model = build_model(cfg.model, codec).to(device)
    # No decay on biases, norms and learned tokens (OpenOCR ``filter_bias_and_bn``).
    groups = param_groups(model, cfg.optim.weight_decay, no_decay_suffixes=("char_token",))
    optimizer = torch.optim.AdamW(groups, lr=cfg.optim.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.optim.lr,
        total_steps=cfg.max_steps,
        pct_start=cfg.optim.warmup_fraction,
        anneal_strategy="cos",
        cycle_momentum=False,
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    step, best, stale, stopped = 0, -1.0, 0, False
    if resumed:
        state = load_checkpoint(run.last_checkpoint, map_location=device)
        _check_same_schedule(state["config"], cfg)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        stale, stopped = state.get("stale", 0), state.get("stopped", False)
        restore_rng_state(state["rng"])
        logger.info("resumed at step %d (best line accuracy %.4f)", step, best)
    else:
        _initialise(model, cfg, paths)
    run.record_inputs(training_inputs(cfg, paths))

    val_sets = [
        _crop_dataset((source,), paths, spec, cfg.seed, None, cfg.data.eval_window)
        for source in cfg.data.val
    ]
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    writer = SummaryWriter(str(run.tensorboard))
    batches = _batches(cfg, paths, codec)

    def save_last() -> None:
        save_checkpoint(
            run.last_checkpoint,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "best": best,
                "stale": stale,
                "stopped": stopped,
                "rng": capture_rng_state(),
                "config": cfg.model_dump(mode="json"),
            },
        )

    def validate() -> None:
        nonlocal best, stale
        results: dict[str, Any] = {"step": step}
        for source, dataset in zip(cfg.data.val, val_sets, strict=True):
            metrics, preds = evaluate_crops(
                model,
                dataset,
                device,
                codec,
                cfg.eval_batch_size,
                cfg.data.real_workers,
                cfg.amp,
                f"val {source.dataset}",
            )
            for key, value in asdict(metrics).items():
                writer.add_scalar(f"val_{source.dataset}/{key}", value, step)
            results[source.dataset] = asdict(metrics)
            logger.info(
                "step %d | val %s: line acc %.4f, CER %.4f, full MRZ %.4f",
                step,
                source.dataset,
                metrics.line_accuracy,
                metrics.cer,
                metrics.full_mrz_accuracy,
            )
        if val_sets:
            primary = results[cfg.data.val[0].dataset]["line_accuracy"]
            stale = 0 if primary > best else stale + 1
            if primary > best:
                best = primary
                save_checkpoint(
                    run.best_checkpoint,
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "metrics": results,
                        "config": cfg.model_dump(mode="json"),
                    },
                )
                write_predictions(preds, run.root / "val_predictions.jsonl")
                logger.info("new best line accuracy %.4f at step %d", best, step)
        run.write_json("metrics.json", {"best_line_accuracy": best, "last": results})

    model.train()
    if step == 0 and val_sets:
        validate()  # zero-shot reference point
    with bar("train", total=cfg.max_steps, unit="step") as progress:
        progress.update(step)
        running = torch.zeros((), device=device)  # summed on device: no sync per step
        data_wait, window_start = 0.0, time.perf_counter()
        while step < cfg.max_steps and not stopped:
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                fetch_start = time.perf_counter()
                batch = next(batches)
                data_wait += time.perf_counter() - fetch_start
                images = batch.model_input(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(images)
                log_probs = logits.float().log_softmax(-1).permute(1, 0, 2)  # (T, B, C)
                input_lengths = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
                loss = ctc(
                    log_probs,
                    batch.targets.to(device),
                    input_lengths.to(device),
                    batch.target_lengths.to(device),
                )
                scaler.scale(loss / cfg.grad_accum).backward()
                running += loss.detach() / cfg.grad_accum
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            progress.update(1)

            if step % cfg.log_every == 0:
                avg = running.item() / cfg.log_every
                running.zero_()
                elapsed = time.perf_counter() - window_start
                steps_per_sec, data_share = cfg.log_every / elapsed, data_wait / elapsed
                writer.add_scalar("train/loss", avg, step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
                writer.add_scalar("perf/steps_per_sec", steps_per_sec, step)
                writer.add_scalar("perf/data_wait_fraction", data_share, step)
                progress.set_postfix(loss=f"{avg:.4f}", data=f"{data_share:.0%}", refresh=False)
                if step % cfg.eval_every == 0:
                    logger.info(
                        "step %d | loss %.4f | %.2f steps/s, %.0f%% of the time waiting for data",
                        step,
                        avg,
                        steps_per_sec,
                        100 * data_share,
                    )
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                validate()
                if cfg.patience is not None and stale >= cfg.patience:
                    stopped = True
                    logger.info(
                        "early stop at step %d: %d validations without a new best", step, stale
                    )
            if step % cfg.checkpoint_every == 0 or step == cfg.max_steps or stopped:
                save_last()
            if step % cfg.log_every == 0:  # validation and saving are not training throughput
                data_wait, window_start = 0.0, time.perf_counter()
    writer.close()
    logger.info("finished %s: best line accuracy %.4f", run.root, best)
    return run
