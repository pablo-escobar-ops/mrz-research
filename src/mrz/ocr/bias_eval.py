"""Regex-biasing experiment (notebook 07): greedy CTC vs WFST regex-biased decoding.

Protocol (NOT IN PAPER where marked):

1. **Grammar coverage**: share of ground-truth lines (every split) that their position grammar
   accepts. A rejected true line is a guaranteed regression of the bias.
2. **Posteriors** of the deployed recognizer are computed once per crop set (GPU) and cached;
   every decoding variant reuses them, so differences come from decoding alone.
3. **Tuning** of ``alpha`` on MIDV-2020 **validation** crops; the test sets are only used to
   report (the paper's alpha tables, reproduced as a sweep, are on its test data).
4. **Test** on MIDV-500 / MIDV-LAIT ground-truth crops with the OCR protocol (DEVIATIONS #23):
   corpus metrics, document-bootstrap intervals, paired Wilcoxon + BH against greedy.
5. **Error analysis**: lines the bias fixed vs broke, confusion pairs before and after.

The line's grammar is chosen from geometry only: its index and the number of lines in its
image (all lines of the image in the crop index, cut-off ones included).
"""

import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field
from torch.utils.data import DataLoader

from mrz.eval.stats import benjamini_hochberg, paired_wilcoxon
from mrz.eval.text_metrics import confusion_pairs, line_counts
from mrz.ocr.augment import WindowConfig
from mrz.ocr.codec import CtcCodec, Decoded
from mrz.ocr.crops import LineCrop, select_crops
from mrz.ocr.data import Collate, CropDataset, worker_init
from mrz.ocr.evaluate import CropPrediction, EvalResult, score_predictions, summarize_crops
from mrz.ocr.preprocess import OcrInputSpec
from mrz.ocr.regex_fst import compile_regex, mrz_line_regex
from mrz.ocr.wfst_decoder import RegexBiasConfig, RegexBiasedDecoder
from mrz.utils.config import StrictModel
from mrz.utils.progress import track

Position = tuple[int, int]  # (line index, number of lines in the image)


class BiasExperimentConfig(StrictModel):
    """``configs/ocr/regex_bias.yaml``."""

    name: str = "ocr_regex_bias"
    seed: int = 0
    ocr_run: str = "ocr_svtrv2_t_stage2_midv2020"
    detector_run: str = "det_mnv3_unet"  # for the end-to-end comparison (chosen detector)
    val_dataset: str = "midv2020"
    val_max_samples: int = 3000  # deterministic subset, as in OCR training validation
    test_datasets: tuple[str, ...] = ("midv500", "midvlait")
    decoder: RegexBiasConfig = Field(default_factory=RegexBiasConfig)  # pruning etc.
    alphas: tuple[float, ...] = (-0.05, -0.1, -0.25, -0.5, -1.0, -2.0, -3.0)
    include_hard: bool = True
    batch_size: int = 128
    workers: int = 2  # decoding processes (Colab: 2 vCPUs)


def load_recognizer(checkpoint: Path) -> tuple[torch.nn.Module, OcrInputSpec, WindowConfig]:
    """Model, input spec and evaluation crop window of an OCR training checkpoint."""
    from mrz.ocr.model import OcrModelConfig, build_model
    from mrz.utils.checkpoint import load_checkpoint

    state = load_checkpoint(checkpoint)
    config = state["config"]
    model = build_model(OcrModelConfig.model_validate(config["model"]), CtcCodec())
    model.load_state_dict(state["model"])
    spec = OcrInputSpec(int(config["input_height"]), int(config["input_width"]))
    return model, spec, WindowConfig.model_validate(config["data"]["eval_window"])


def val_crops(index: Sequence[LineCrop], max_samples: int, seed: int) -> list[LineCrop]:
    """The validation subset OCR training uses: val split, no cut-off lines, seeded sample."""
    rows = select_crops(index, splits=["val"])
    if len(rows) > max_samples:
        keep = np.random.default_rng(seed).choice(len(rows), max_samples, replace=False)
        rows = [rows[i] for i in sorted(keep)]
    return rows


def positions(crops: Sequence[LineCrop], all_crops: Sequence[LineCrop]) -> list[Position]:
    """``(line_index, n_lines)`` of each crop; ``n_lines`` counts all lines of its image."""
    n_lines = Counter(c.image_id for c in all_crops)
    return [(c.line_index, n_lines[c.image_id]) for c in crops]


def grammar_coverage(
    crops: Sequence[LineCrop], all_crops: Sequence[LineCrop]
) -> tuple[float, list[LineCrop]]:
    """Share of ground-truth lines accepted by their position grammar, and the rejected ones."""
    dfas: dict[Position, Any] = {}
    rejected = []
    for crop, pos in zip(crops, positions(crops, all_crops), strict=True):
        if pos not in dfas:
            try:
                dfas[pos] = compile_regex(mrz_line_regex(*pos))
            except ValueError:
                dfas[pos] = None
        dfa = dfas[pos]
        if dfa is None or not dfa.accepts(crop.text):
            rejected.append(crop)
    return (1.0 - len(rejected) / len(crops)) if crops else 1.0, rejected


@torch.no_grad()
def posteriors(
    model: torch.nn.Module,
    dataset: CropDataset,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 2,
    desc: str = "posteriors",
) -> npt.NDArray[np.float16]:
    """``(N, T, C)`` softmax outputs of ``model`` for every crop (float16 to save memory)."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=Collate(CtcCodec()),
        worker_init_fn=worker_init,
        pin_memory=device.type == "cuda",
    )
    model.eval().to(device)
    out = []
    for batch in track(loader, desc, total=len(loader), unit="batch"):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch.model_input(device))
        out.append(logits.float().softmax(-1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def _decode_chunk(
    probs: npt.NDArray[np.float16], pos: list[Position], config: RegexBiasConfig
) -> tuple[list[Decoded], dict[str, float]]:
    decoder = RegexBiasedDecoder(config)
    decoded = decoder.decode(probs.astype(np.float32), list(pos))
    return decoded, decoder.stats.as_dict()


def decode(
    probs: npt.NDArray[np.float16],
    pos: Sequence[Position],
    config: RegexBiasConfig | None,
    workers: int = 2,
    chunk: int = 256,
) -> tuple[list[Decoded], dict[str, float]]:
    """Decode cached posteriors: greedy if ``config`` is None, else regex-biased.

    Returns:
        Decoded lines and ``{lines, regex_path_rate, fallback_greedy, ms_per_line}``.
    """
    start = time.perf_counter()
    if config is None:
        decoded = CtcCodec().decode(probs.astype(np.float32))
        stats: dict[str, float] = {"lines": len(decoded), "regex_path_rate": 0.0}
    else:
        spans = [slice(i, i + chunk) for i in range(0, len(probs), chunk)]
        jobs = [(probs[s], list(pos[s]), config) for s in spans]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(
                    track(
                        pool.map(_decode_chunk, *zip(*jobs, strict=True)),
                        "decode",
                        len(jobs),
                        "chunk",
                    )
                )
        else:
            parts = [_decode_chunk(*job) for job in track(jobs, "decode", len(jobs), "chunk")]
        decoded = [d for part, _ in parts for d in part]
        n = sum(s["lines"] for _, s in parts)
        stats = {
            "lines": n,
            "regex_path_rate": sum(s["regex_path_rate"] * s["lines"] for _, s in parts) / max(1, n),
            "fallback_greedy": sum(s["fallback_greedy"] for _, s in parts),
        }
    stats["ms_per_line"] = 1000 * (time.perf_counter() - start) / max(1, len(decoded))
    return decoded, stats


def variants(cfg: BiasExperimentConfig) -> dict[str, RegexBiasConfig | None]:
    """Decoding variants: greedy (current), each alpha, and the hard constraint."""
    out: dict[str, RegexBiasConfig | None] = {"greedy": None}
    for alpha in cfg.alphas:
        out[f"alpha={alpha:g}"] = cfg.decoder.model_copy(update={"alpha": alpha})
    if cfg.include_hard:
        out["hard"] = cfg.decoder.model_copy(update={"background": False})
    return out


@dataclass(frozen=True, slots=True)
class VariantResult:
    """One decoding variant on one crop set."""

    name: str
    result: EvalResult
    predictions: list[CropPrediction]
    stats: dict[str, float]

    def row(self, **labels: str) -> dict[str, Any]:
        """Flat table row, metrics in %."""
        m, iv = self.result.metrics, self.result.intervals
        return {
            **labels,
            "variant": self.name,
            "lines": m.n_lines,
            "line_acc": round(100 * m.line_accuracy, 2),
            "line_acc_ci": tuple(round(100 * v, 1) for v in iv["line_accuracy"]),
            "cer": round(100 * m.cer, 3),
            "cer_ci": tuple(round(100 * v, 2) for v in iv["cer"]),
            "pcr": round(100 * m.pcr, 2),
            "full_mrz": round(100 * m.full_mrz_accuracy, 2),
            "regex_path": round(100 * self.stats.get("regex_path_rate", 0.0), 1),
            "ms_per_line": round(self.stats["ms_per_line"], 2),
        }


def run_variant(
    name: str,
    config: RegexBiasConfig | None,
    probs: npt.NDArray[np.float16],
    crops: Sequence[LineCrop],
    pos: Sequence[Position],
    workers: int = 2,
) -> VariantResult:
    """Decode and score one variant (OCR protocol of ``mrz.ocr.evaluate``)."""
    decoded, stats = decode(probs, pos, config, workers)
    _, preds = summarize_crops(crops, decoded)
    return VariantResult(name, score_predictions(preds), preds, stats)


def select_variant(results: Sequence[VariantResult]) -> VariantResult:
    """Best biased variant by line accuracy, then CER (validation only)."""
    biased = [r for r in results if r.name != "greedy"]
    return max(biased, key=lambda r: (r.result.metrics.line_accuracy, -r.result.metrics.cer))


def paired_against(
    baseline: dict[str, VariantResult], others: dict[str, dict[str, VariantResult]]
) -> list[dict[str, Any]]:
    """Paired Wilcoxon (per-line CER and exact match) of each variant vs the baseline, BH."""
    rows: list[dict[str, Any]] = []
    for dataset, base in baseline.items():
        base_preds = {p.crop_id: p for p in base.predictions}
        for name, variant in others.get(dataset, {}).items():
            other = {p.crop_id: p for p in variant.predictions}
            ids = sorted(base_preds)
            for metric in ("cer", "exact"):

                def value(p: CropPrediction, metric: str = metric) -> float:
                    if metric == "exact":
                        return float(p.prediction == p.text)
                    return line_counts(p.prediction, p.text).cer

                a = [value(base_preds[i]) for i in ids]
                b = [value(other[i]) for i in ids]
                test = paired_wilcoxon(a, b)
                rows.append(
                    {
                        "dataset": dataset,
                        "variant": name,
                        "metric": metric,
                        "baseline": round(float(np.mean(a)), 5),
                        "variant_value": round(float(np.mean(b)), 5),
                        "p_value": test.p_value,
                    }
                )
    for row, adjusted in zip(rows, benjamini_hochberg([r["p_value"] for r in rows]), strict=True):
        row["p_adjusted"] = adjusted
    return rows


def changes(baseline: VariantResult, variant: VariantResult, examples: int = 8) -> dict[str, Any]:
    """Lines the variant fixed, broke, or changed while staying wrong (public data only)."""
    base = {p.crop_id: p for p in baseline.predictions}
    fixed, broken, other = [], [], []
    for p in variant.predictions:
        b = base[p.crop_id]
        if b.prediction == p.prediction:
            continue
        if p.prediction == p.text:
            fixed.append((b.prediction, p.prediction, p.text))
        elif b.prediction == b.text:
            broken.append((b.prediction, p.prediction, p.text))
        else:
            other.append((b.prediction, p.prediction, p.text))
    keys = ("greedy", "biased", "truth")
    return {
        "fixed": len(fixed),
        "broken": len(broken),
        "changed_still_wrong": len(other),
        "fixed_examples": [dict(zip(keys, x, strict=True)) for x in fixed[:examples]],
        "broken_examples": [dict(zip(keys, x, strict=True)) for x in broken[:examples]],
    }


def top_confusions(result: VariantResult, n: int = 10) -> list[tuple[str, int]]:
    """Most frequent (truth -> prediction) substitutions on near-miss lines."""
    preds = [p.prediction for p in result.predictions]
    texts = [p.text for p in result.predictions]
    pairs = confusion_pairs(preds, texts)
    return [(f"{gt}->{pr}", k) for (gt, pr), k in pairs.most_common(n)]


def summary(results: dict[str, dict[str, VariantResult]]) -> dict[str, Any]:
    """JSON-ready metrics of every dataset x variant."""
    return {
        dataset: {
            name: {**asdict(v.result.metrics), "intervals": v.result.intervals, "stats": v.stats}
            for name, v in by_variant.items()
        }
        for dataset, by_variant in results.items()
    }
