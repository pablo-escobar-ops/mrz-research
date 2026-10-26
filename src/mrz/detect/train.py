"""Detector training (paper, Sec. II-B), shared by both candidates.

Paper protocol: AdamW, lr 3e-4, OneCycle with cosine annealing, 30 epochs, BCE + Dice with an
increased foreground weight, fixed seed, checkpoint selected on the best validation IoU.

* epochs are counted in optimizer steps (``len(train) // batch_size`` per epoch), so a
  Colab disconnect resumes mid-epoch from ``last.pt`` with the exact LR schedule position;
* validation (mIoU on MIDV-2020 val, at cache resolution) after every epoch; ``best.pt`` by mIoU;
* AMP fp16, gradient accumulation, optional gradient clipping;
* the frozen DINOv2 backbone gets no optimizer state and runs without autograd.

NOT IN PAPER: batch size, weight decay, warm-up share, gradient clipping, validation subset.
"""

import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import Field
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mrz.data.schema import Split
from mrz.detect.augment import DetAugConfig
from mrz.detect.cache import read_index, select_samples
from mrz.detect.data import DetDataset, Item
from mrz.detect.evaluate import evaluate_samples, write_predictions
from mrz.detect.losses import BceDiceLoss, LossConfig
from mrz.detect.model import DetModelConfig, build_detector, count_parameters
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
from mrz.utils.training import infinite, param_groups, worker_init

logger = get_logger(__name__)


class DetSource(StrictModel):
    """A slice of a detector cache."""

    dataset: str
    splits: tuple[Split, ...] | None = None  # None: all splits
    clip_frame_stride: int = 1  # near-duplicate video-frame sub-sampling (NOT IN PAPER)
    include_templates: bool = False  # flat MIDV-2020 template scans (the paper excludes them)
    max_samples: int | None = None  # deterministic random subset (e.g. faster validation)


class DetDataConfig(StrictModel):
    """Training and validation data."""

    train: tuple[DetSource, ...] = ()
    val: tuple[DetSource, ...] = ()
    augment: DetAugConfig = DetAugConfig()
    workers: int = 2  # Colab free has 2 vCPUs


class DetOptimConfig(StrictModel):
    """AdamW + OneCycle (cosine), paper: lr 3e-4."""

    lr: float = 3e-4
    weight_decay: float = 1e-4  # NOT IN PAPER
    warmup_fraction: float = 0.1  # OneCycle pct_start, NOT IN PAPER
    grad_clip: float | None = None  # NOT IN PAPER


class DetTrainConfig(StrictModel):
    """One detector training run (``configs/detect/*.yaml``)."""

    name: str
    seed: int = 0
    model: DetModelConfig = DetModelConfig()
    data: DetDataConfig = DetDataConfig()
    optim: DetOptimConfig = DetOptimConfig()
    loss: LossConfig = LossConfig()
    batch_size: int = 16
    grad_accum: int = 1
    epochs: int = 30
    threshold: float = Field(0.5, gt=0.0, lt=1.0)  # mask threshold (paper: mIoU at 0.5)
    checkpoint_every: int = 500
    log_every: int = 50
    eval_batch_size: int = 32
    amp: bool = True
    # Fine-tuning: start from this checkpoint's weights (a best.pt path, or a run name whose
    # latest best.pt is used) instead of the ImageNet / DINOv2 initialisation.
    init_checkpoint: str | None = None


@dataclass(frozen=True, slots=True)
class DetTrainPaths:
    """Filesystem roots used by training (from ``mrz.colab.resolve_paths`` on Colab).

    Attributes:
        runs_root: Run directories (Drive).
        cache_root: Detector caches, one subdirectory per dataset (local VM disk).
    """

    runs_root: Path
    cache_root: Path


def _dataset(
    sources: tuple[DetSource, ...],
    paths: DetTrainPaths,
    size: int,
    seed: int,
    augment: DetAugConfig | None,
) -> DetDataset:
    selected = []
    cache_dirs: dict[str, Path] = {}
    for source in sources:
        cache_dir = paths.cache_root / source.dataset
        cache_dirs[source.dataset] = cache_dir
        rows = select_samples(
            read_index(cache_dir),
            splits=source.splits,
            clip_frame_stride=source.clip_frame_stride,
            include_templates=source.include_templates,
        )
        if source.max_samples is not None and len(rows) > source.max_samples:
            keep = np.random.default_rng(seed).choice(len(rows), source.max_samples, replace=False)
            rows = [rows[i] for i in sorted(keep)]
        logger.info("%s %s: %d images", source.dataset, source.splits or "all", len(rows))
        selected.extend(rows)
    return DetDataset(selected, cache_dirs, size, augment)


def _batches(dataset: DetDataset, cfg: DetTrainConfig) -> Iterator[Item]:
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.data.workers,
        worker_init_fn=worker_init,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.data.workers > 0,
        prefetch_factor=4 if cfg.data.workers > 0 else None,
    )
    return infinite(loader)


_SCHEDULE_KEYS = ("epochs", "batch_size", "grad_accum", "optim", "data")


def _check_same_schedule(saved: dict[str, Any], cfg: DetTrainConfig) -> None:
    """Raise if a resumed run's schedule or training data differs from ``cfg``.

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


def steps_per_epoch(n_train: int, cfg: DetTrainConfig) -> int:
    """Optimizer steps in one epoch (full batches only, at least one)."""
    return max(1, n_train // (cfg.batch_size * cfg.grad_accum))


def training_inputs(cfg: DetTrainConfig, paths: DetTrainPaths) -> dict[str, Path]:
    """Files a training session consumes, for ``RunContext.record_inputs``.

    The detector caches are rebuilt on every session (``ensure_cache``), so their index and
    its provenance sidecar (which pins the manifest it was built from) are recorded each time.
    """
    inputs: dict[str, Path] = {}
    for source in (*cfg.data.train, *cfg.data.val):
        cache_dir = paths.cache_root / source.dataset
        for name in ("index.jsonl", "index.jsonl.provenance.json", "cache.json"):
            inputs[f"det_cache/{source.dataset}/{name}"] = cache_dir / name
    return inputs


def train(cfg: DetTrainConfig, paths: DetTrainPaths, resume: bool = True) -> RunContext:
    """Run (or resume) one detector training run. Returns the run directory."""
    seed_everything(cfg.seed)
    run, resumed = start_run(paths.runs_root, cfg.name, cfg, resume=resume)
    device = get_device()
    torch.backends.cudnn.benchmark = True  # fixed input size
    size = cfg.model.input_size

    if not cfg.data.train:
        raise ValueError("data.train needs at least one source")
    train_set = _dataset(cfg.data.train, paths, size, cfg.seed, cfg.data.augment)
    val_sets = [_dataset((s,), paths, size, cfg.seed, None) for s in cfg.data.val]
    run.record_inputs(training_inputs(cfg, paths))
    per_epoch = steps_per_epoch(len(train_set), cfg)
    total_steps = per_epoch * cfg.epochs

    # Resuming loads every weight from last.pt, so pretrained weights are only fetched once.
    model_cfg = cfg.model.model_copy(update={"pretrained": cfg.model.pretrained and not resumed})
    if cfg.init_checkpoint is not None:
        model_cfg = model_cfg.model_copy(update={"pretrained": False})
    model = build_detector(model_cfg).to(device)
    if cfg.init_checkpoint is not None and not resumed:
        source = resolve_checkpoint(cfg.init_checkpoint, paths.runs_root)
        model.load_state_dict(load_checkpoint(source)["model"])
        logger.info("initialised from %s", source)
    logger.info(
        "%s: %.2fM parameters, %.2fM trainable; %d steps (%d per epoch)",
        cfg.model.arch,
        count_parameters(model) / 1e6,
        count_parameters(model, trainable_only=True) / 1e6,
        total_steps,
        per_epoch,
    )
    optimizer = torch.optim.AdamW(param_groups(model, cfg.optim.weight_decay), lr=cfg.optim.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.optim.lr,
        total_steps=total_steps,
        pct_start=cfg.optim.warmup_fraction,
        anneal_strategy="cos",
        cycle_momentum=False,
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = BceDiceLoss(cfg.loss).to(device)
    step, best = 0, -1.0
    if resumed:
        state = load_checkpoint(run.last_checkpoint, map_location=device)
        _check_same_schedule(state["config"], cfg)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        restore_rng_state(state["rng"])
        logger.info("resumed at step %d (best mIoU %.4f)", step, best)

    writer = SummaryWriter(str(run.tensorboard))
    batches = _batches(train_set, cfg)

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
                "rng": capture_rng_state(),
                "config": cfg.model_dump(mode="json"),
            },
        )

    def validate() -> None:
        nonlocal best
        epoch = step // per_epoch
        results: dict[str, Any] = {"step": step, "epoch": epoch}
        for source, dataset in zip(cfg.data.val, val_sets, strict=True):
            metrics, preds = evaluate_samples(
                model,
                dataset,
                device,
                cfg.eval_batch_size,
                cfg.data.workers,
                cfg.amp,
                cfg.threshold,
                f"val {source.dataset}",
            )
            for key, value in asdict(metrics).items():
                writer.add_scalar(f"val_{source.dataset}/{key}", value, step)
            results[source.dataset] = asdict(metrics)
            logger.info(
                "epoch %d | val %s: mIoU %.4f, object F1 %.4f",
                epoch,
                source.dataset,
                metrics.miou,
                metrics.f1,
            )
        if val_sets:
            primary = results[cfg.data.val[0].dataset]["miou"]
            if primary > best:
                best = primary
                save_checkpoint(
                    run.best_checkpoint,
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "epoch": epoch,
                        "metrics": results,
                        "config": cfg.model_dump(mode="json"),
                    },
                )
                write_predictions(preds, run.root / "val_predictions.jsonl")
                logger.info("new best mIoU %.4f at epoch %d", best, epoch)
        run.write_json("metrics.json", {"best_miou": best, "last": results})

    model.train()
    with bar("train", total=total_steps, unit="step") as progress:
        progress.update(step)
        running = torch.zeros((), device=device)
        data_wait, window_start = 0.0, time.perf_counter()
        while step < total_steps:
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                fetch_start = time.perf_counter()
                images, masks, _ = next(batches)
                data_wait += time.perf_counter() - fetch_start
                images = images.to(device, non_blocking=True).float()
                masks = masks.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(images)
                loss = criterion(logits, masks)
                scaler.scale(loss / cfg.grad_accum).backward()
                running += loss.detach() / cfg.grad_accum
            if cfg.optim.grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            progress.update(1)

            if step % cfg.log_every == 0:
                avg = running.item() / cfg.log_every
                running.zero_()
                elapsed = time.perf_counter() - window_start
                data_share = data_wait / elapsed
                writer.add_scalar("train/loss", avg, step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
                writer.add_scalar("perf/steps_per_sec", cfg.log_every / elapsed, step)
                writer.add_scalar("perf/data_wait_fraction", data_share, step)
                progress.set_postfix(
                    epoch=f"{step / per_epoch:.1f}",
                    loss=f"{avg:.4f}",
                    data=f"{data_share:.0%}",
                    refresh=False,
                )
            if step % per_epoch == 0 or step == total_steps:
                validate()
            if step % cfg.checkpoint_every == 0 or step % per_epoch == 0 or step == total_steps:
                save_last()
            if step % cfg.log_every == 0:
                data_wait, window_start = 0.0, time.perf_counter()
    writer.close()
    logger.info("finished %s: best mIoU %.4f", run.root, best)
    return run
