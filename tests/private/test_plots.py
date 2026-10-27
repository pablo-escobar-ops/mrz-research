from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")

from mrz.pipeline.evaluate import E2EPrediction
from mrz.private import plots
from mrz.private.cli import bundle_root

TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]
WRONG_NUMBER = [TD3[0], "L898902C86" + TD3[1][10:]]  # one character of the document number

INTAKE = {
    "rows": 10,
    "usable_images": 9,
    "excluded_rows": {"image file not found": 1},
    "documents": 4,
    "images_by_split": {"test": 2, "train": 5, "val": 2},
    "documents_by_split": {"test": 1, "train": 2, "val": 1},
    "images_by_format": {"TD3": 9},
    "images_by_capture": {"photo": 9},
    "check_digits_valid_share": 1.0,
}
PREPARE = {"by_split": {"train": {"annotated": 3, "failed": 2}, "test": {"aligned": 2}}}
OCR = {
    "lines": 4,
    "documents": 1,
    "rows": [
        {
            "variant": "baseline/greedy",
            "line_acc": 50.0,
            "line_acc_ci": [10.0, 90.0],
            "cer": 2.0,
            "cer_ci": [0.5, 4.0],
            "full_mrz": 50.0,
        },
        {
            "variant": "finetuned/regex",
            "line_acc": 100.0,
            "line_acc_ci": [100.0, 100.0],
            "cer": 0.0,
            "cer_ci": [0.0, 0.0],
            "full_mrz": 100.0,
        },
    ],
    "changes_vs_baseline_greedy": {"finetuned/regex": {"fixed": 2, "broken": 0}},
    "top_confusions": {"baseline/greedy": [["3->8", 1]], "finetuned/greedy": []},
    "paired_vs_baseline_greedy": [
        {
            "variant": "finetuned/regex",
            "metric": "exact",
            "baseline": 0.5,
            "variant_value": 1.0,
            "p_adjusted": 0.01,
        },
    ],
}
E2E = {
    "images": 2,
    "documents": 1,
    "rows": [
        {
            "system": system,
            "full_mrz_accuracy": acc,
            "line_accuracy": acc,
            "cer": 1.0,
            "intervals": {"full_mrz_accuracy": [acc, acc]},
            "outcomes": {"valid_rate": 0.5, "failure_no_mask": 0.5},
            "timing_ms": {"total": 9.0},
        }
        for system, acc in (("baseline", 50.0), ("finetuned", 100.0))
    ],
    "paired": [
        {"system": "finetuned", "metric": "cer", "mean_a": 0.02, "mean_b": 0.01, "p_adjusted": 0.2},
    ],
}


COLLECTION = {
    "parsing": {
        "records": 140,
        "labels": 137,
        "documents": 34,
        "records_per_day": {"2026-10-01": 41, "2026-10-02": 40},
        "problems": {"mrz_text length matches no ICAO layout": 1},
        "check_digits_valid_share": 0.99,
    },
    "images": {
        "labelled": 137,
        "already_present": 0,
        "downloaded": 136,
        "failed": {"image not found in the bucket": 1},
    },
    "csv": {
        "rows": 136,
        "images_by_split": {"train": 104, "val": 20, "test": 12},
        "documents_by_split": {"train": 26, "val": 5, "test": 3},
    },
}


def _pred(image_id: str, pred: list[str], cer: float) -> E2EPrediction:
    return E2EPrediction(
        image_id=image_id,
        doc_id="d",
        capture="photo",
        doc_fully_visible=True,
        gt=TD3,
        pred=pred,
        candidate="quad",
        valid=pred == TD3,
        failure=None,
        cer=cer,
        line_accuracy=float(pred == TD3),
        exact=pred == TD3,
    )


def test_every_figure_renders_and_saves(tmp_path: Path) -> None:
    figures = {
        "data": plots.plot_data(INTAKE, PREPARE),
        "data_before_prepare": plots.plot_data(INTAKE),
        "ocr": plots.plot_ocr_benchmark(OCR),
        "ocr_skipped": plots.plot_ocr_benchmark({"skipped": "no test crops"}),
        "confusions": plots.plot_confusions(OCR),
        "e2e": plots.plot_e2e(E2E),
        "e2e_skipped": plots.plot_e2e({}),
        "collection": plots.plot_collection(COLLECTION),
        "collection_empty": plots.plot_collection({}),
    }
    for name, fig in figures.items():
        assert plots.save(fig, tmp_path, name).stat().st_size > 1000
    # The notebook's display call saves aggregate figures to report/figures on the way.
    assert plots.show(figures["e2e"], tmp_path / "report", "e2e") is figures["e2e"]
    assert (tmp_path / "report" / "figures" / "e2e.png").is_file()


def test_breakdown_by_format_field_and_change() -> None:
    preds = {
        "baseline": [_pred("a", TD3, 0.0), _pred("b", WRONG_NUMBER, 0.01)],
        "finetuned": [_pred("a", TD3, 0.0), _pred("b", TD3, 0.0)],
    }
    out = plots.e2e_breakdown(preds)
    assert out["by_format"]["baseline"] == {"TD3": {"images": 2, "full_mrz": 50.0}}
    assert out["by_capture"]["finetuned"] == {"photo": {"images": 2, "full_mrz": 100.0}}
    assert out["fields"]["baseline"]["document_number"] == 50.0
    assert out["fields"]["baseline"]["surname"] == 100.0  # line 1 was read exactly
    assert out["fields"]["finetuned"]["document_number"] == 100.0
    assert out["vs_baseline"] == {"finetuned": {"better": 1, "same": 1, "worse": 0}}
    assert plots.plot_e2e_breakdown(out, preds) is not None


def test_verdict_states_direction_and_significance() -> None:
    text = plots.verdict({"ocr": OCR, "end_to_end": E2E})
    assert "| OCR crops: finetuned/regex | line accuracy | 50.00 | 100.00 | +50.00 |" in text
    assert "**better**" in text
    assert "| end to end: finetuned | CER (lower is better) |" in text
    assert "no significant change" in text  # p = 0.2
    assert "run the benchmark" in plots.verdict({})


def test_training_curves_from_tensorboard(tmp_path: Path) -> None:
    tensorboard = pytest.importorskip("torch.utils.tensorboard")
    writer = tensorboard.SummaryWriter(str(tmp_path / "tb"))
    for step, (loss, acc) in enumerate([(1.0, 0.5), (0.5, 0.8), (0.4, 0.7)]):
        writer.add_scalar("train/loss", loss, step)
        writer.add_scalar("val_private/line_accuracy", acc, step)
        writer.add_scalar("val_private/n_lines", 26, step)
    writer.close()
    scalars = plots.read_scalars(tmp_path / "tb")
    assert scalars["val_private/line_accuracy"][0] == [0, 1, 2]
    fig = plots.plot_training(tmp_path, "run")
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.axison]
    assert titles == ["train/loss", "val_private/line_accuracy"]  # set sizes are not plotted


def test_bundle_root_walks_up(tmp_path: Path) -> None:
    (tmp_path / "BUNDLE_MANIFEST.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notebooks").mkdir()
    assert bundle_root(tmp_path / "notebooks") == tmp_path.resolve()
