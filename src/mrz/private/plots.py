"""Figures for the on-prem notebook (``notebooks/09_onprem_finetune.ipynb``).

Every function returns a matplotlib ``Figure`` built from aggregates: the ``report/*.json``
files the workflow writes, the TensorBoard scalars of the fine-tuning runs, and breakdowns
computed here from the on-prem end-to-end predictions (``e2e_breakdown``, counts and rates
only). These figures can be saved to ``report/figures`` with ``save``.

``failure_gallery`` is the exception: it shows company images and MRZ text. It is for looking
at on the company machine only, is never saved, and the notebook keeps it off by default.

Colours follow the system, never the rank: baseline blue, fine-tuned orange, fine-tuned +
regex aqua (the first three slots of the categorical palette, distinguishable under colour
blindness). Regex-biased decoding of a model is the model's colour with hatching. Outcomes
(better / worse, fixed / broken, located / failed) use green / red / grey, never a system
colour, and always carry a text label or legend.
"""

import json
import textwrap
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mrz.core.errors import MrzError
from mrz.core.formats import infer_format
from mrz.core.parse import parse_mrz

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from mrz.data.schema import ManifestRecord
    from mrz.pipeline.evaluate import E2EPrediction

BASELINE, FINETUNED, REGEX = "#2a78d6", "#eb6834", "#1baf7a"
SYSTEM_COLORS = {"baseline": BASELINE, "finetuned": FINETUNED, "finetuned+regex": REGEX}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Outcomes (better / worse, fixed / broken, located / failed): never a system colour.
GOOD, GOOD_LIGHT, BAD = "#1f7a3a", "#8cc29b", "#c43c3b"
STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 9.5,
    "legend.frameon": False,
    "hatch.color": SURFACE,
    "hatch.linewidth": 1.2,
}
FIELDS = (
    "document_number",
    "birth_date",
    "expiry_date",
    "surname",
    "given_names",
    "nationality",
    "issuing_state",
    "sex",
)
SPLITS = ("train", "val", "test", "unassigned")  # display order (mrz.private.intake)
# Paired-test metric names: per image end to end, per line on crops ("exact" = line read exactly).
METRIC_NAMES = {
    "full_mrz_accuracy": "full MRZ correct",
    "line_accuracy": "line accuracy",
    "exact": "line accuracy",
    "cer": "CER (lower is better)",
}
# Localization outcomes (mrz.private.localize), in reading order.
LOCALIZATIONS = {"annotated": GOOD, "aligned": GOOD_LIGHT, "failed": BAD}


def _figure(rows: int, cols: int, width: float = 4.2, height: float = 3.2) -> tuple["Figure", Any]:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        rows, cols, figsize=(width * cols, height * rows), squeeze=False, layout="constrained"
    )
    plt.close(fig)  # returned figures display once in Jupyter, not twice
    return fig, axes


def _style() -> Any:
    import matplotlib as mpl

    rc: Any = STYLE  # the stubs type rcParams keys as literals
    return mpl.rc_context(rc)


def _model_style(variant: str) -> dict[str, Any]:
    """Bar style of an OCR variant ``<model>/<decoding>``."""
    model, _, decoding = variant.partition("/")
    return {
        "color": SYSTEM_COLORS.get(model, MUTED),
        "hatch": "///" if decoding == "regex" else None,
        "edgecolor": SURFACE,
        "linewidth": 2,
    }


def _bars(
    ax: "Axes",
    labels: Sequence[str],
    values: Sequence[float],
    styles: Sequence[dict[str, Any]],
    intervals: Sequence[Sequence[float] | None] | None = None,
    fmt: str = "{:.1f}",
) -> None:
    """Vertical bars with optional 95% intervals and a value label on each bar."""
    x = np.arange(len(labels))
    for i, (value, style) in enumerate(zip(values, styles, strict=True)):
        ax.bar(x[i], value, width=0.62, **style)
        ci = intervals[i] if intervals else None
        if ci:
            ax.errorbar(
                x[i],
                value,
                yerr=[[value - ci[0]], [ci[1] - value]],
                color=INK,
                capsize=4,
                linewidth=1.2,
            )
        top = ci[1] if ci else value
        ax.annotate(
            fmt.format(value),
            (x[i], top),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=8.5,
        )
    long = max(map(len, labels), default=0) > 10
    ax.set_xticks(x, labels, rotation=20 if long else 0, ha="right" if long else "center")
    pad = (max(len(labels), 3) - len(labels)) / 2  # one or two bars stay bar-sized, centred
    ax.set_xlim(-0.6 - pad, len(labels) - 0.4 + pad)
    ax.margins(y=0.15)
    if min(values, default=0) >= 0:
        ax.set_ylim(bottom=0)


def _counts_panel(ax: "Axes", counts: dict[str, int], title: str) -> None:
    order = {s: i for i, s in enumerate(SPLITS)}
    labels = sorted(counts, key=lambda k: (order.get(k, len(order)), -counts[k], k))
    _bars(
        ax, labels, [counts[k] for k in labels], [{"color": BASELINE}] * len(labels), fmt="{:.0f}"
    )
    ax.set_title(title, loc="left")


def _integer_ticks(axis: Any) -> None:
    """Whole-number ticks only (counts)."""
    from matplotlib.ticker import MaxNLocator

    axis.set_major_locator(MaxNLocator(integer=True))


def _empty(ax: "Axes", title: str, message: str) -> None:
    ax.set_title(title, loc="left")
    ax.text(
        0.5, 0.5, message, ha="center", va="center", color=MUTED, transform=ax.transAxes, wrap=True
    )
    ax.set_axis_off()


# --- reports ------------------------------------------------------------------------------


def load_reports(report_dir: Path) -> dict[str, Any]:
    """``{step: payload}`` of every ``report/<step>.json`` written so far."""
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(report_dir.glob("*.json"))
    }


def save(fig: "Figure", report_dir: Path, name: str) -> Path:
    """Save an aggregate figure to ``report/figures/<name>.png`` (transferable).

    Only figures from this module's aggregate functions belong there, never
    ``failure_gallery``: text drawn into a PNG is invisible to the leak scan.
    """
    path = report_dir / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    return path


def show(fig: "Figure", report_dir: Path | None = None, name: str = "") -> "Figure":
    """Display a figure in the notebook; with ``report_dir``, also ``save`` it there first.

    Outside IPython (scripts, tests) the figure is only saved.
    """
    if report_dir is not None:
        save(fig, report_dir, name)
    try:
        from IPython.display import display
    except ImportError:
        return fig
    display(fig)
    return fig


def plot_data(intake: dict[str, Any], prepare: dict[str, Any] | None = None) -> "Figure":
    """Intake and localization: what the company data turned into."""
    with _style():
        fig, axes = _figure(2, 3)
        _counts_panel(axes[0, 0], intake.get("documents_by_split", {}), "Documents per split")
        _counts_panel(axes[0, 1], intake.get("images_by_split", {}), "Images per split")
        _counts_panel(axes[0, 2], intake.get("images_by_format", {}), "Images per MRZ format")
        _counts_panel(axes[1, 0], intake.get("images_by_capture", {}), "Images per capture")
        excluded = intake.get("excluded_rows", {})
        ax = axes[1, 1]
        if excluded:
            labels = sorted(excluded, key=lambda k: excluded[k])
            ax.barh(
                [textwrap.fill(k, 22) for k in labels],
                [excluded[k] for k in labels],
                color=BAD,
                height=0.6,
            )
            pad = (max(len(labels), 3) - len(labels)) / 2  # one reason stays bar-sized
            ax.set_ylim(-0.5 - pad, len(labels) - 0.5 + pad)
            _integer_ticks(ax.xaxis)
            ax.grid(axis="x", color=GRID)
            ax.grid(axis="y", visible=False)
            for i, k in enumerate(labels):
                ax.annotate(
                    str(excluded[k]),
                    (excluded[k], i),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                )
            ax.set_title(
                f"Excluded CSV rows ({sum(excluded.values())} of {intake['rows']})", loc="left"
            )
        else:
            _empty(ax, "Excluded CSV rows", f"none of {intake.get('rows', 0)} rows")
        ax = axes[1, 2]
        by_split = (prepare or {}).get("by_split")
        if by_split:
            splits = [s for s in SPLITS if s in by_split]
            bottom = np.zeros(len(splits))
            for outcome, color in LOCALIZATIONS.items():
                values = np.array([by_split[s].get(outcome, 0) for s in splits], float)
                ax.bar(
                    splits,
                    values,
                    bottom=bottom,
                    color=color,
                    width=0.62,
                    label=outcome,
                    edgecolor=SURFACE,
                    linewidth=2,
                )
                bottom += values
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, fontsize=8)
            ax.set_title("How the MRZ lines were located", loc="left")
        else:
            _empty(ax, "How the MRZ lines were located", "run the prepare step")
        valid = 100 * intake.get("check_digits_valid_share", 0)
        fig.suptitle(
            f"{intake.get('usable_images', 0)} usable images of {intake.get('documents', 0)} "
            f"documents; check digits valid on {valid:.1f}%",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return fig


def _reasons_panel(ax: "Axes", counts: dict[str, int], title: str, empty: str) -> None:
    """Horizontal bars of counts by (content-free) reason, largest first."""
    if not counts:
        _empty(ax, title, empty)
        return
    labels = sorted(counts, key=lambda k: counts[k])
    ax.barh(
        [textwrap.fill(k, 26) for k in labels], [counts[k] for k in labels], color=BAD, height=0.6
    )
    for i, k in enumerate(labels):
        ax.annotate(
            str(counts[k]),
            (counts[k], i),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    pad = (max(len(labels), 3) - len(labels)) / 2
    ax.set_ylim(-0.5 - pad, len(labels) - 0.5 + pad)
    _integer_ticks(ax.xaxis)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")


def plot_collection(report: dict[str, Any]) -> "Figure":
    """Dataset collection (``cli.collect_dataset``): days, exclusions, downloads, splits."""
    parsing = report.get("parsing", {})
    images = report.get("images", {})
    csv = report.get("csv", {})
    with _style():
        fig, axes = _figure(2, 2, width=5.6, height=3.3)
        ax = axes[0, 0]
        per_day = parsing.get("records_per_day", {})
        if per_day:
            days = list(per_day)
            ax.bar(range(len(days)), [per_day[d] for d in days], color=BASELINE, width=0.8)
            step = max(1, len(days) // 8)  # at most ~8 date labels
            ax.set_xticks(range(0, len(days), step), days[::step], rotation=30, ha="right")
            ax.set_ylabel("label records")
            ax.set_title(f"Label records per day ({len(days)} days)", loc="left")
        else:
            _empty(ax, "Label records per day", "no label files parsed")
        _reasons_panel(
            axes[0, 1],
            parsing.get("problems", {}),
            f"Records excluded or flagged (of {parsing.get('records', 0)})",
            "every record usable",
        )
        ax = axes[1, 0]
        outcome = {
            "already on disk": images.get("already_present", 0),
            "downloaded": images.get("downloaded", 0),
        }
        failed = images.get("failed", {})
        outcome.update({f"failed: {k}": v for k, v in failed.items()})
        names = list(outcome)
        ax.barh(
            [textwrap.fill(n, 24) for n in names],
            [outcome[n] for n in names],
            height=0.6,
            color=[GOOD_LIGHT, GOOD, *[BAD] * len(failed)],
        )
        for i, n in enumerate(names):
            ax.annotate(
                str(outcome[n]),
                (outcome[n], i),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Images ({images.get('labelled', 0)} labelled)", loc="left")
        ax = axes[1, 1]
        by_split = csv.get("documents_by_split", {})
        if by_split:
            splits = [s for s in SPLITS if s in by_split]
            x = np.arange(len(splits))
            docs = [by_split[s] for s in splits]
            imgs = [csv.get("images_by_split", {}).get(s, 0) for s in splits]
            for offset, values, color, label in (
                (-0.2, docs, BASELINE, "documents"),
                (0.2, imgs, MUTED, "images"),
            ):
                bars = ax.bar(x + offset, values, width=0.38, color=color, label=label)
                ax.bar_label(bars, fontsize=8, padding=2)
            ax.set_xticks(x, splits)
            ax.margins(y=0.15)
            ax.legend(fontsize=8, loc="upper right")
            ax.set_title("Split by document", loc="left")
        else:
            _empty(ax, "Split by document", "CSV not written yet")
        fig.suptitle(
            f"{parsing.get('labels', 0)} labelled images of {parsing.get('documents', 0)} "
            f"documents -> {csv.get('rows', 0)} CSV rows; check digits valid on "
            f"{100 * parsing.get('check_digits_valid_share', 0):.1f}%",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return fig


# --- training -----------------------------------------------------------------------------


def read_scalars(tb_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    """``{tag: (steps, values)}`` of every TensorBoard scalar in ``tb_dir``."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    acc.Reload()
    out: dict[str, tuple[list[int], list[float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        out[tag] = ([e.step for e in events], [e.value for e in events])
    return out


def plot_training(run_dir: Path, title: str) -> "Figure":
    """Loss, learning rate and every validation metric of one fine-tuning run."""
    scalars = read_scalars(run_dir / "tb")
    tags: list[str] = [t for t in ("train/loss", "train/lr") if t in scalars]
    # Validation metrics only: not the set sizes (n_*) or spreads (*_std).
    tags += sorted(
        t
        for t in scalars
        if t.startswith("val_")
        and not t.rpartition("/")[2].startswith("n_")
        and not t.endswith("_std")
    )
    with _style():
        cols = min(3, max(1, len(tags)))
        fig, axes = _figure(max(1, -(-len(tags) // cols)), cols, width=4.0, height=2.8)
        flat = axes.ravel()
        for ax in flat[len(tags) :]:
            ax.set_axis_off()
        if not tags:
            _empty(flat[0], title, "no TensorBoard scalars yet")
            return fig
        for ax, tag in zip(flat, tags, strict=False):
            steps, values = scalars[tag]
            ax.plot(
                steps,
                values,
                color=BASELINE if tag.startswith("train") else FINETUNED,
                linewidth=2,
                marker="o" if len(steps) < 40 else None,
                markersize=4,
            )
            if tag.startswith("val_") and values:
                lower_is_better = "cer" in tag or "loss" in tag
                best = int(np.argmin(values) if lower_is_better else np.argmax(values))
                if steps[0] == 0:  # evaluated before the first update: the shipped baseline
                    ax.axhline(values[0], color=MUTED, linewidth=1, linestyle="--")
                    ax.annotate(
                        "start = baseline",
                        (steps[-1], values[0]),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="right",
                        fontsize=7.5,
                        color=MUTED,
                    )
                ax.scatter([steps[best]], [values[best]], s=70, color=INK, zorder=3)
                right = steps[best] > (steps[0] + steps[-1]) / 2
                ax.annotate(
                    f"best {values[best]:.4g}\nstep {steps[best]}",
                    (steps[best], values[best]),
                    xytext=(-8 if right else 8, -6 if not lower_is_better else 6),
                    textcoords="offset points",
                    fontsize=8,
                    ha="right" if right else "left",
                    va="top" if not lower_is_better else "bottom",
                )
                ax.margins(y=0.2)
            ax.set_title(tag, loc="left", fontsize=9.5)
            ax.set_xlabel("step")
        fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    return fig


# --- benchmark ----------------------------------------------------------------------------


def plot_ocr_benchmark(ocr: dict[str, Any]) -> "Figure":
    """OCR on the test line crops: accuracy, CER and changes vs the baseline."""
    with _style():
        fig, axes = _figure(1, 4, width=3.6, height=3.4)
        if "rows" not in ocr:
            _empty(axes[0, 0], "OCR on line crops", ocr.get("skipped", "not run"))
            for ax in axes[0, 1:]:
                ax.set_axis_off()
            return fig
        rows = ocr["rows"]
        labels = [r["variant"] for r in rows]
        styles = [_model_style(v) for v in labels]
        _bars(
            axes[0, 0],
            labels,
            [r["line_acc"] for r in rows],
            styles,
            [r["line_acc_ci"] for r in rows],
        )
        axes[0, 0].set_title("Line accuracy % (95% CI)", loc="left")
        _bars(
            axes[0, 1],
            labels,
            [r["cer"] for r in rows],
            styles,
            [r["cer_ci"] for r in rows],
            fmt="{:.2f}",
        )
        axes[0, 1].set_title("CER % (95% CI), lower is better", loc="left")
        _bars(axes[0, 2], labels, [r["full_mrz"] for r in rows], styles)
        axes[0, 2].set_title("Full MRZ correct %", loc="left")
        ax = axes[0, 3]
        changes = ocr.get("changes_vs_baseline_greedy", {})
        names = list(changes)
        x = np.arange(len(names))
        fixed = [changes[n]["fixed"] for n in names]
        broken = [-changes[n]["broken"] for n in names]
        ax.bar(x, fixed, width=0.62, color=GOOD, label="fixed", edgecolor=SURFACE)
        ax.bar(x, broken, width=0.62, color=BAD, label="broken", edgecolor=SURFACE)
        for i in range(len(names)):
            ax.annotate(
                f"+{fixed[i]}",
                (x[i], fixed[i]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )
            if broken[i]:  # a "0" label would sit on the tick labels
                ax.annotate(
                    f"{broken[i]}",
                    (x[i], broken[i]),
                    xytext=(0, -3),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=8.5,
                )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(x, names, rotation=20, ha="right")
        ax.set_ylim(bottom=min(min(broken, default=0) * 1.25, -0.5))
        ax.set_ylabel("test lines")
        ax.margins(y=0.2)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Lines vs baseline/greedy", loc="left")
        fig.suptitle(
            f"OCR on {ocr['lines']} test lines of {ocr['documents']} documents "
            "(hatched = regex-biased decoding)",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return fig


def plot_confusions(ocr: dict[str, Any], variants: Iterable[str] = ()) -> "Figure":
    """Most frequent character substitutions (truth -> read) per variant."""
    top = ocr.get("top_confusions", {})
    names = list(variants) or [v for v in ("baseline/greedy", "finetuned/greedy") if v in top]
    with _style():
        fig, axes = _figure(1, max(1, len(names)), width=4.2, height=3.4)
        if not names:
            _empty(axes[0, 0], "Character confusions", "no OCR benchmark yet")
            return fig
        largest = max((k for n in names for _, k in top[n]), default=1)
        for ax, name in zip(axes[0], names, strict=True):
            pairs = list(reversed(top[name]))
            if not pairs:
                _empty(ax, name, "no substitutions")
                continue
            ax.barh(
                [p for p, _ in pairs],
                [k for _, k in pairs],
                height=0.6,
                color=_model_style(name)["color"],
            )
            ax.set_xlim(0, largest * 1.15)
            ax.grid(axis="x", color=GRID)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{name}: truth -> read", loc="left")
            ax.set_xlabel("substitutions")
    return fig


def plot_e2e(end_to_end: dict[str, Any]) -> "Figure":
    """End to end on the test images: Table IV metrics, failure modes and latency."""
    with _style():
        fig, axes = _figure(1, 4, width=3.6, height=3.4)
        if "rows" not in end_to_end:
            _empty(axes[0, 0], "End to end", end_to_end.get("skipped", "not run"))
            for ax in axes[0, 1:]:
                ax.set_axis_off()
            return fig
        rows = end_to_end["rows"]
        labels = [r["system"] for r in rows]
        styles = [{"color": SYSTEM_COLORS.get(s, MUTED)} for s in labels]
        for ax, key, title, fmt in (
            (axes[0, 0], "full_mrz_accuracy", "Full MRZ correct % (95% CI)", "{:.1f}"),
            (axes[0, 1], "line_accuracy", "Line accuracy % (95% CI)", "{:.1f}"),
            (axes[0, 2], "cer", "CER % (95% CI), lower is better", "{:.2f}"),
        ):
            _bars(
                ax,
                labels,
                [r[key] for r in rows],
                styles,
                [r["intervals"].get(key) for r in rows],
                fmt=fmt,
            )
            ax.set_title(title, loc="left")
        ax = axes[0, 3]
        reasons = sorted({k for r in rows for k in r["outcomes"] if k.startswith("failure_")})
        reasons.append("check digits invalid")
        width = 0.8 / max(1, len(rows))
        for j, row in enumerate(rows):
            values = [100 * row["outcomes"].get(k, 0.0) for k in reasons[:-1]]
            values.append(100 * (1 - row["outcomes"].get("valid_rate", 1.0)))
            ax.barh(
                np.arange(len(reasons)) + (j - (len(rows) - 1) / 2) * width,
                values,
                height=width,
                color=styles[j]["color"],
                label=labels[j],
            )
        ax.set_yticks(
            np.arange(len(reasons)), [r.removeprefix("failure_").replace("_", " ") for r in reasons]
        )
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of test images")
        ax.set_xlim(0, 100)
        ax.set_ylim(max(len(reasons), 3) - 0.5, -0.5)  # one reason stays bar-sized
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=3)
        ax.set_title("Failure modes", loc="left")
        timing = ", ".join(
            f"{r['system']} {r['timing_ms'].get('total', float('nan')):.0f} ms/image" for r in rows
        )
        fig.suptitle(
            f"End to end on {end_to_end['images']} test images of {end_to_end['documents']} "
            f"documents (per-image means as in the paper's Table IV). Latency: {timing}",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
    return fig


def verdict(benchmark: dict[str, Any], alpha: float = 0.05) -> str:
    """Markdown: every system's change vs the baseline, with its BH-adjusted significance."""

    def line(name: str, metric: str, before: float, after: float, p_adj: float) -> str:
        delta = 100 * (after - before)
        better = delta < 0 if "cer" in metric else delta > 0
        if p_adj >= alpha:
            word = "no significant change"
        else:
            word = "**better**" if better else "**worse**"
        return (
            f"| {name} | {METRIC_NAMES.get(metric, metric)} | {100 * before:.2f} | "
            f"{100 * after:.2f} | {delta:+.2f} | "
            f"{p_adj:.3g} | {word} |"
        )

    out = [
        "| system | metric | baseline % | system % | Δ pt | p (BH) | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in benchmark.get("end_to_end", {}).get("paired", []):
        out.append(
            line(
                f"end to end: {row['system']}",
                row["metric"],
                row["mean_a"],
                row["mean_b"],
                row["p_adjusted"],
            )
        )
    for row in benchmark.get("ocr", {}).get("paired_vs_baseline_greedy", []):
        out.append(
            line(
                f"OCR crops: {row['variant']}",
                row["metric"],
                row["baseline"],
                row["variant_value"],
                row["p_adjusted"],
            )
        )
    if len(out) == 2:
        return "No paired comparison yet: run the benchmark step."
    return "\n".join(out) + (
        f"\n\nPaired Wilcoxon tests on the same test images (lines for OCR), Benjamini-Hochberg"
        f" adjusted; significant means p < {alpha}. Baseline = shipped public-data models with"
        " greedy decoding."
    )


# --- breakdowns from the on-prem predictions ----------------------------------------------


def _fields(lines: Sequence[str]) -> dict[str, str] | None:
    try:
        record = parse_mrz(lines)
    except (MrzError, ValueError, IndexError):
        return None
    return {f: getattr(record, f) for f in FIELDS}


def _format(lines: Sequence[str]) -> str:
    try:
        return infer_format(lines).value
    except (MrzError, ValueError, IndexError):
        return "other"


def load_predictions(predictions_dir: Path) -> dict[str, list["E2EPrediction"]]:
    """``{system: predictions}`` from ``onprem_only/predictions/e2e_<system>.jsonl``."""
    from mrz.pipeline.evaluate import read_predictions

    order = {s: i for i, s in enumerate(SYSTEM_COLORS)}  # baseline first: colours and deltas
    files = sorted(
        predictions_dir.glob("e2e_*.jsonl"),
        key=lambda p: (order.get(p.stem.removeprefix("e2e_"), len(order)), p.stem),
    )
    return {p.stem.removeprefix("e2e_"): read_predictions(p) for p in files}


def e2e_breakdown(predictions: dict[str, list["E2EPrediction"]]) -> dict[str, Any]:
    """Aggregate end-to-end accuracy by MRZ format, by capture and by MRZ field.

    Returns counts and rates only (transferable): ``{"by_format": {system: {format: {"images",
    "full_mrz"}}}, "by_capture": ..., "fields": {system: {field: accuracy}}, "vs_baseline":
    {system: {"better", "same", "worse"}}, "cer_quantiles": {system: {q: cer}}}``.
    """
    out: dict[str, Any] = {
        "by_format": {},
        "by_capture": {},
        "fields": {},
        "vs_baseline": {},
        "cer_quantiles": {},
    }
    baseline = predictions.get("baseline")
    for system, preds in predictions.items():
        for key, group_of in (
            ("by_format", lambda p: _format(p.gt)),
            ("by_capture", lambda p: p.capture),
        ):
            groups: dict[str, list[bool]] = {}
            for p in preds:
                groups.setdefault(group_of(p), []).append(p.exact)
            out[key][system] = {
                g: {"images": len(v), "full_mrz": round(100 * sum(v) / len(v), 2)}
                for g, v in sorted(groups.items())
            }
        correct: Counter[str] = Counter()
        scored = 0
        for p in preds:
            truth = _fields(p.gt)
            if truth is None:
                continue
            scored += 1
            read = _fields(p.pred) or {}
            correct.update(f for f in FIELDS if read.get(f) == truth[f])
        out["fields"][system] = {
            "images": scored,
            **{f: round(100 * correct[f] / max(1, scored), 2) for f in FIELDS},
        }
        cers = np.array([p.cer for p in preds])
        out["cer_quantiles"][system] = {
            q: round(100 * float(np.quantile(cers, float(q))), 3) for q in ("0.5", "0.9", "0.99")
        }
        if baseline is not None and system != "baseline":
            base = {p.image_id: p.cer for p in baseline}
            diffs = [p.cer - base[p.image_id] for p in preds if p.image_id in base]
            out["vs_baseline"][system] = {
                "better": sum(d < -1e-9 for d in diffs),
                "same": sum(abs(d) <= 1e-9 for d in diffs),
                "worse": sum(d > 1e-9 for d in diffs),
            }
    return out


def _grouped(
    ax: "Axes", table: dict[str, dict[str, Any]], value: str, title: str, percent: bool = True
) -> None:
    """Bars of ``table[system][group][value]``, grouped by ``group``, one colour per system."""
    systems = list(table)
    groups = sorted({g for s in systems for g in table[s]})
    width = 0.8 / max(1, len(systems))
    x = np.arange(len(groups))
    for j, system in enumerate(systems):
        values = [table[system].get(g, {}).get(value, 0.0) for g in groups]
        bars = ax.bar(
            x + (j - (len(systems) - 1) / 2) * width,
            values,
            width=width,
            color=SYSTEM_COLORS.get(system, MUTED),
            label=system,
            edgecolor=SURFACE,
            linewidth=1.5,
        )
        ax.bar_label(bars, fmt="%.1f" if percent else "%.3g", fontsize=7.5, padding=2)
    pad = (max(len(groups), 2) - len(groups)) / 2  # a single group stays group-sized
    ax.set_xlim(-0.6 - pad, len(groups) - 0.4 + pad)
    if percent:
        counts = [max(table[s].get(g, {}).get("images", 0) for s in systems) for g in groups]
        ax.set_xticks(x, [f"{g}\n(n={n})" for g, n in zip(groups, counts, strict=True)])
        ax.set_ylim(0, 110)
    else:
        ax.set_xticks(x, groups)
        ax.margins(y=0.15)
    ax.set_title(title, loc="left")


def _system_legend(fig: "Figure", systems: Iterable[str]) -> None:
    """One legend for the whole figure: every panel colours the systems the same way."""
    from matplotlib.patches import Patch

    handles = [Patch(color=SYSTEM_COLORS.get(s, MUTED), label=s) for s in systems]
    fig.legend(handles=handles, loc="outside upper right", ncols=len(handles), fontsize=9)


def plot_e2e_breakdown(
    breakdown: dict[str, Any], predictions: dict[str, list["E2EPrediction"]] | None = None
) -> "Figure":
    """Accuracy by format, capture and field; per-image CER distribution and changes."""
    with _style():
        fig, axes = _figure(2, 3, width=4.4, height=3.3)
        _system_legend(fig, breakdown["fields"])
        _grouped(axes[0, 0], breakdown["by_format"], "full_mrz", "Full MRZ correct % by format")
        _grouped(axes[0, 1], breakdown["by_capture"], "full_mrz", "Full MRZ correct % by capture")
        ax = axes[0, 2]
        systems = list(breakdown["fields"])
        y = np.arange(len(FIELDS))
        height = 0.8 / max(1, len(systems))
        for j, system in enumerate(systems):
            ax.barh(
                y + (j - (len(systems) - 1) / 2) * height,
                [breakdown["fields"][system][f] for f in FIELDS],
                height=height,
                color=SYSTEM_COLORS.get(system, MUTED),
                label=system,
            )
        ax.set_yticks(y, [f.replace("_", " ") for f in FIELDS])
        ax.invert_yaxis()
        low = min((breakdown["fields"][s][f] for s in systems for f in FIELDS), default=0)
        ax.set_xlim(max(0.0, low - 5), 100)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title("Field read exactly, % of images", loc="left")
        ax = axes[1, 0]
        if predictions:
            for system, preds in predictions.items():
                cers = np.sort(np.array([100 * p.cer for p in preds]))
                share = np.arange(1, len(cers) + 1) / len(cers) * 100
                ax.step(
                    cers,
                    share,
                    where="post",
                    color=SYSTEM_COLORS.get(system, MUTED),
                    linewidth=2,
                    label=system,
                )
            ax.set_xscale("symlog", linthresh=1)
            ticks = [0, 1, 2, 5, 10, 20, 50, 100]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlim(0, max(100.0, ax.get_xlim()[1]))
            ax.set_xlabel("per-image CER % (log scale beyond 1%)")
            ax.set_ylabel("% of images at or below")
            ax.set_title("Per-image CER distribution", loc="left")
        else:
            _empty(ax, "Per-image CER distribution", "predictions not loaded")
        ax = axes[1, 1]
        changes = breakdown["vs_baseline"]
        if changes:
            names = list(changes)
            left = np.zeros(len(names))
            for outcome, color in (("better", GOOD), ("same", GRID), ("worse", BAD)):
                values = np.array([changes[n][outcome] for n in names], float)
                ax.barh(
                    names,
                    values,
                    left=left,
                    color=color,
                    label=outcome,
                    height=0.55,
                    edgecolor=SURFACE,
                    linewidth=2,
                )
                for i, v in enumerate(values):
                    if v:
                        ax.text(
                            left[i] + v / 2,
                            i,
                            f"{int(v)}",
                            ha="center",
                            va="center",
                            fontsize=8.5,
                            color=INK,
                        )
                left += values
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("test images")
            ax.legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
            ax.set_title("Per-image CER vs baseline", loc="left")
        else:
            _empty(ax, "Per-image CER vs baseline", "needs the baseline predictions")
        ax = axes[1, 2]
        quantiles = breakdown["cer_quantiles"]
        table = {
            s: {f"p{float(q) * 100:g}": {"value": v} for q, v in qs.items()}
            for s, qs in quantiles.items()
        }
        _grouped(ax, table, "value", "Per-image CER % quantiles", percent=False)
    return fig


def _compare_lines(truth: Sequence[str], read: Sequence[str]) -> list[str]:
    """``truth`` / ``read`` / ``^`` marks for every line on both sides (monospace text).

    Every line of either side is listed: a wrong line count is itself a failure to see.
    """
    out = []
    for i in range(max(len(truth), len(read))):
        gt = truth[i] if i < len(truth) else ""
        got = read[i] if i < len(read) else None
        width = max(len(gt), len(got or ""))
        marks = "".join(
            " " if a == b else "^"
            for a, b in zip(gt.ljust(width), (got or "").ljust(width), strict=True)
        )
        shown = "(none)" if got is None else got or "(empty)"
        out += [f"truth {gt or '(none)'}", f"read  {shown}", f"      {marks}"]
    return out


def _draw_quads(ax: "Axes", block: Any, lines: Sequence[Any], color: str) -> None:
    """MRZ block (thick) and line quads (thin, numbered) as closed polygons."""
    from matplotlib.patches import Polygon

    if block is not None:
        ax.add_patch(Polygon(np.asarray(block), closed=True, fill=False, ec=color, lw=2.2))
    for i, quad in enumerate(lines, start=1):
        q = np.asarray(quad)
        ax.add_patch(Polygon(q, closed=True, fill=False, ec=color, lw=1.0, ls="--"))
        ax.annotate(
            str(i),
            q[0],
            xytext=(-9, 0),
            textcoords="offset points",
            color=color,
            fontsize=8,
            fontweight="bold",
            va="top",
        )


def localization_gallery(
    rows: Sequence[dict[str, Any]],
    images_root: Path,
    outcome: str,
    n: int = 6,
    seed: int = 0,
) -> "Figure":
    """Random examples of one localization outcome. ON-PREM VIEWING ONLY.

    Args:
        rows: ``mrz.private.localize.read_localization`` rows (``onprem_only``).
        images_root: Company images.
        outcome: ``"success"`` (annotated or aligned) or ``"failed"``.
        n: Number of examples.
        seed: Which examples (another seed shows others).

    Each row: the whole image with the MRZ block and its lines (green: used for training and
    testing; red: the best rejected candidate, if any), a zoom on the block, and the known
    MRZ vs the baseline's reading of that block. Shows company images and MRZ text: never
    save it, never transfer the notebook with it.
    """
    import random

    import cv2

    from mrz.data.imageio import read_bgr

    wanted = {"success": ("annotated", "aligned"), "failed": ("failed",)}[outcome]
    pool = [r for r in rows if r["localization"] in wanted]
    picks = random.Random(seed).sample(pool, min(n, len(pool)))
    color = GOOD if outcome == "success" else BAD
    title = "Located MRZ lines" if outcome == "success" else "Images whose MRZ was not located"
    with _style():
        fig, axes = _figure(max(1, len(picks)), 3, width=4.6, height=3.0)
        if not picks:
            _empty(axes[0, 0], title, f"no {outcome} examples")
            for ax in axes[0, 1:]:
                ax.set_axis_off()
            return fig
        fig.suptitle(
            f"{title}: {len(picks)} of {len(pool)} (seed {seed})",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
        for (full, zoom, info), row in zip(axes, picks, strict=False):
            image = cv2.cvtColor(read_bgr(images_root / row["image_path"]), cv2.COLOR_BGR2RGB)
            for ax in (full, zoom, info):
                ax.set_axis_off()
            full.imshow(image)
            _draw_quads(full, row["block"], row["line_quads"], color)
            zoom.imshow(image)
            _draw_quads(zoom, row["block"], row["line_quads"], color)
            if row["block"] is not None:
                q = np.asarray(row["block"])
                pad = 0.15 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
                zoom.set_xlim(q[:, 0].min() - pad, q[:, 0].max() + pad)
                zoom.set_ylim(q[:, 1].max() + pad, q[:, 1].min() - pad)  # image y points down
            else:
                zoom.text(
                    0.5,
                    0.5,
                    "no MRZ block found",
                    ha="center",
                    va="center",
                    color=BAD,
                    transform=zoom.transAxes,
                )
            cer = row["align_cer"]
            head = [
                f"{row['localization']}  ({row['split']})"
                + (f"  baseline CER {100 * cer:.1f}%" if cer is not None else ""),
                textwrap.fill(row["reason"], 60) if row["reason"] else "",
                "",
            ]
            body = (
                _compare_lines(row["texts"], row["reading"])
                if row["reading"]
                else [
                    "known MRZ (not read: corners annotated)" if row["block"] else "",
                    *row["texts"],
                ]
            )
            info.text(
                0,
                0.5,
                "\n".join([*head, *body]),
                family="monospace",
                fontsize=7,
                va="center",
                transform=info.transAxes,
                color=INK,
            )
    return fig


def failure_gallery(
    predictions: Sequence["E2EPrediction"],
    records: Sequence["ManifestRecord"],
    images_root: Path,
    n: int = 6,
) -> "Figure":
    """Worst test images of one system with truth vs reading. ON-PREM VIEWING ONLY.

    Shows company images and MRZ text: never save it, never transfer the notebook with it.
    """
    import cv2

    from mrz.data.imageio import read_bgr

    paths = {r.image_id: r.image_path for r in records}
    worst = sorted((p for p in predictions if not p.exact), key=lambda p: -p.cer)[:n]
    with _style():
        fig, axes = _figure(max(1, len(worst)), 1, width=11, height=3.0)
        if not worst:
            _empty(axes[0, 0], "Failures", "every test image was read exactly")
            return fig
        for ax, p in zip(axes[:, 0], worst, strict=False):
            image = cv2.cvtColor(read_bgr(images_root / paths[p.image_id]), cv2.COLOR_BGR2RGB)
            inset = ax.inset_axes((0, 0, 0.35, 1))
            inset.imshow(image)
            inset.set_axis_off()
            ax.set_axis_off()
            text = [
                f"CER {100 * p.cer:.1f}%  candidate {p.candidate}  failure {p.failure}  "
                f"lines read {len(p.pred)} of {len(p.gt)}",
                "",
                *_compare_lines(p.gt, p.pred),
            ]
            ax.text(
                0.37,
                0.5,
                "\n".join(text),
                family="monospace",
                fontsize=8,
                va="center",
                transform=ax.transAxes,
                color=INK,
            )
    return fig
