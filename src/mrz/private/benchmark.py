"""Baseline vs fine-tuned benchmark on the private **test** documents (aggregates only).

1. OCR on line crops of the test split (annotated or aligned lines): the baseline and the
   fine-tuned recognizer, each with greedy CTC and (optionally) regex-biased decoding
   (DEVIATIONS #30). Corpus metrics with 95% document-bootstrap intervals, paired Wilcoxon +
   Benjamini-Hochberg against the baseline, counts of lines fixed / broken.
2. End to end on every test image (whatever its localization): baseline detector + recognizer
   vs fine-tuned (fine-tuned detector if one was trained, else the baseline detector).
   Paper Table IV metrics (per-image means) with intervals, paired tests.

Nothing per-sample is returned: per-line and per-image predictions stay in memory, or under
``onprem_only/`` when ``predictions_dir`` is given.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from mrz.data.manifest import e2e_usable
from mrz.data.schema import ManifestRecord
from mrz.ocr import bias_eval as rb
from mrz.ocr.crops import LineCrop, read_index, select_crops
from mrz.ocr.data import CropDataset
from mrz.ocr.wfst_decoder import RegexBiasConfig, RegexBiasedDecoder
from mrz.pipeline import evaluate as e2e
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.pipeline import MrzPipeline
from mrz.pipeline.torch_backend import load_torch_detector, load_torch_recognizer
from mrz.utils.config import StrictModel
from mrz.utils.device import get_device
from mrz.utils.logging import get_logger

logger = get_logger(__name__)


class PrivateBenchmarkConfig(StrictModel):
    """``configs/private/onprem.yaml``: ``benchmark``."""

    regex_bias: bool = True  # also report regex-biased decoding (notebook 07)
    decoder: RegexBiasConfig = Field(default_factory=lambda: RegexBiasConfig(alpha=-2.0))
    batch_size: int = 64
    workers: int = 2  # decoding processes
    end_to_end: bool = True
    e2e_batch_size: int = 4
    io_workers: int = 2


def _ocr_variants(cfg: PrivateBenchmarkConfig) -> dict[str, RegexBiasConfig | None]:
    out: dict[str, RegexBiasConfig | None] = {"greedy": None}
    if cfg.regex_bias:
        out["regex"] = cfg.decoder
    return out


def ocr_benchmark(
    models: dict[str, Path],
    crops_dir: Path,
    cfg: PrivateBenchmarkConfig,
) -> dict[str, Any]:
    """OCR on the test-split line crops of every model and decoding variant."""
    index = read_index(crops_dir)
    test: list[LineCrop] = select_crops(index, splits=["test"])
    if not test:
        return {"skipped": "no test-split line crops (no test image could be localized)"}
    positions = rb.positions(test, index)
    device = get_device()
    results: dict[str, rb.VariantResult] = {}
    for name, checkpoint in models.items():
        model, spec, window = rb.load_recognizer(checkpoint)
        dataset = CropDataset(test, {"private": crops_dir}, None, window, spec)
        probs = rb.posteriors(model, dataset, device, cfg.batch_size, desc=f"posteriors {name}")
        for variant, config in _ocr_variants(cfg).items():
            key = f"{name}/{variant}"
            results[key] = rb.run_variant(key, config, probs, test, positions, cfg.workers)
    baseline = results["baseline/greedy"]
    others = {k: v for k, v in results.items() if k != "baseline/greedy"}
    paired = rb.paired_against({"test": baseline}, {"test": others})
    changes = {}
    for key, result in others.items():
        counts = rb.changes(baseline, result)
        changes[key] = {k: counts[k] for k in ("fixed", "broken", "changed_still_wrong")}
    return {
        "lines": len(test),
        "documents": len({c.doc_id for c in test}),
        "rows": [v.row(split="test") for v in results.values()],
        "metrics": rb.summary({"test": results})["test"],
        "paired_vs_baseline_greedy": paired,
        "changes_vs_baseline_greedy": changes,
        "top_confusions": {k: rb.top_confusions(v) for k, v in results.items()},
    }


def e2e_benchmark(
    records: Sequence[ManifestRecord],
    images_root: Path,
    systems: dict[str, tuple[Path, Path, bool]],
    pipeline_cfg: PipelineConfig,
    cfg: PrivateBenchmarkConfig,
    predictions_dir: Path | None = None,
) -> dict[str, Any]:
    """End to end on the test images for each ``name -> (detector, recognizer, regex)``."""
    test = [r for r in records if r.split == "test" and e2e_usable(r)]
    if not test:
        return {"skipped": "no usable test images"}
    preds: dict[str, list[e2e.E2EPrediction]] = {}
    rows = []
    for name, (det_ckpt, ocr_ckpt, regex) in systems.items():
        decoder = RegexBiasedDecoder(cfg.decoder) if regex else None
        with MrzPipeline(
            load_torch_detector(det_ckpt), load_torch_recognizer(ocr_ckpt), pipeline_cfg, decoder
        ) as pipeline:
            p, times, wall = e2e.predict_records(
                pipeline, test, images_root, cfg.e2e_batch_size, cfg.io_workers, desc=f"e2e {name}"
            )
        result = e2e.score(p, times, wall)
        preds[name] = p
        if predictions_dir is not None:  # on-prem only: contains MRZ text
            e2e.write_predictions(p, predictions_dir / f"e2e_{name}.jsonl")
        rows.append(
            {
                "system": name,
                **{k: round(100 * v, 3) for k, v in result.headline().items()},
                "corpus_cer": round(100 * result.metrics.cer, 3),
                "detection_quality": round(100 * result.detection_quality, 2),
                "intervals": {
                    k: [round(100 * x, 2) for x in v] for k, v in result.intervals.items()
                },
                "outcomes": {k: round(v, 4) for k, v in result.outcomes.items()},
                "timing_ms": {k: round(v, 1) for k, v in result.timing.items()},
            }
        )
    baseline = next(iter(preds))
    paired = []
    for name in list(preds)[1:]:
        for row in e2e.paired_comparison({"test": preds[baseline]}, {"test": preds[name]}):
            paired.append({"baseline": baseline, "system": name, **row})
    return {
        "images": len(test),
        "documents": len({r.doc_id for r in test}),
        "rows": rows,
        "paired": paired,
    }


def markdown(report: dict[str, Any]) -> str:
    """Human-readable summary of a benchmark report (aggregates only)."""
    out = ["# Private benchmark: baseline vs fine-tuned (test documents)", ""]
    ocr = report.get("ocr", {})
    if "rows" in ocr:
        out += [
            f"## OCR on line crops ({ocr['lines']} lines, {ocr['documents']} documents)",
            "",
            "| model / decoding | line acc % | 95% CI | CER % | 95% CI | full MRZ % |",
            "|---|---|---|---|---|---|",
        ]
        for r in ocr["rows"]:
            out.append(
                f"| {r['variant']} | {r['line_acc']} | {r['line_acc_ci']} | {r['cer']} | "
                f"{r['cer_ci']} | {r['full_mrz']} |"
            )
        out += ["", "Paired tests vs baseline/greedy (BH-adjusted p):", ""]
        for p in ocr["paired_vs_baseline_greedy"]:
            out.append(
                f"- {p['variant']} {p['metric']}: {p['variant_value']:.4f} "
                f"vs {p['baseline']:.4f}, p_adj = {p['p_adjusted']:.3g}"
            )
        out.append("")
    elif ocr:
        out += ["## OCR on line crops", "", f"Skipped: {ocr.get('skipped')}", ""]
    end = report.get("end_to_end", {})
    if "rows" in end:
        out += [
            f"## End to end ({end['images']} images, {end['documents']} documents; "
            "per-image means)",
            "",
            "| system | full MRZ % | line acc % | CER % | detection quality % |",
            "|---|---|---|---|---|",
        ]
        for r in end["rows"]:
            out.append(
                f"| {r['system']} | {r['full_mrz_accuracy']} | {r['line_accuracy']} | {r['cer']} | "
                f"{r['detection_quality']} |"
            )
        out += ["", "Paired tests vs the baseline system (BH-adjusted p):", ""]
        for p in end["paired"]:
            out.append(
                f"- {p['system']} {p['metric']}: {p['mean_b']:.4f} "
                f"vs {p['mean_a']:.4f}, p_adj = {p['p_adjusted']:.3g}"
            )
    return "\n".join(out) + "\n"
