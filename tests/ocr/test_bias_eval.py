import numpy as np
import pytest

pytest.importorskip("torch")

from ctc_fakes import LINE1, LINE2, posteriors
from mrz.ocr import bias_eval as rb
from mrz.ocr.crops import LineCrop
from mrz.ocr.wfst_decoder import RegexBiasConfig


def crop(image: str, index: int, text: str, doc: str = "d1", cut_off: bool = False) -> LineCrop:
    return LineCrop.model_validate(
        {
            "crop_id": f"{image}_{index}",
            "path": "x.jpg",
            "text": text,
            "line_index": index,
            "inner_box": (0.0, 0.0, 1.0, 1.0),
            "cut_off": cut_off,
            "dataset": "midv500",
            "split": "test",
            "sensitivity": "public",
            "doc_id": doc,
            "doc_type": "t",
            "image_id": image,
            "capture": "frame",
            "sequence": None,
            "frame": None,
        }
    )


def test_positions_count_all_lines_of_the_image() -> None:
    rows = [crop("a", 0, LINE1), crop("a", 1, LINE2, cut_off=True), crop("b", 0, LINE1)]
    kept = [rows[0], rows[2]]
    # Image "a" has 2 lines even though one is cut off; "b" only has 1 line in the index.
    assert rb.positions(kept, rows) == [(0, 2), (0, 1)]


def test_grammar_coverage() -> None:
    rows = [crop("a", 0, LINE1), crop("a", 1, LINE2), crop("b", 0, LINE1), crop("b", 1, "A")]
    rate, rejected = rb.grammar_coverage(rows, rows)
    assert rate == 0.75 and [c.crop_id for c in rejected] == ["b_1"]
    # A 1-line "image" has no MRZ grammar: counted as rejected, not an error.
    rate, rejected = rb.grammar_coverage(rows[:1], rows[:1])
    assert rate == 0.0 and len(rejected) == 1


def test_variants_and_selection() -> None:
    cfg = rb.BiasExperimentConfig(alphas=(-0.1, -2.0))
    names = list(rb.variants(cfg))
    assert names == ["greedy", "alpha=-0.1", "alpha=-2", "hard"]
    assert rb.variants(cfg)["hard"].background is False  # type: ignore[union-attr]


@pytest.mark.parametrize("workers", [1, 2])
def test_bias_fixes_lines_and_is_scored_like_the_ocr_protocol(workers: int) -> None:
    # Two images; in each, the birth-date 0 of line 2 is read as O by greedy decoding.
    rows = [crop(img, i, t, doc=img) for img in ("a", "b") for i, t in enumerate((LINE1, LINE2))]
    probs = np.stack(
        [
            posteriors(t, {15: ("O", 0.5)} if i == 1 else None)
            for img in ("a", "b")
            for i, t in enumerate((LINE1, LINE2))
        ]
    ).astype(np.float16)
    pos = rb.positions(rows, rows)
    greedy = rb.run_variant("greedy", None, probs, rows, pos, workers)
    biased = rb.run_variant("alpha=-2", RegexBiasConfig(alpha=-2.0), probs, rows, pos, workers)
    assert greedy.result.metrics.line_accuracy == 0.5
    assert biased.result.metrics.line_accuracy == 1.0
    assert biased.stats["regex_path_rate"] == 1.0 and biased.stats["ms_per_line"] > 0
    assert rb.select_variant([greedy, biased]).name == "alpha=-2"
    change = rb.changes(greedy, biased)
    assert (change["fixed"], change["broken"], change["changed_still_wrong"]) == (2, 0, 0)
    assert change["fixed_examples"][0]["truth"] == LINE2
    assert rb.top_confusions(greedy) == [("0->O", 2)] and rb.top_confusions(biased) == []
    row = biased.row(dataset="x")
    assert row["line_acc"] == 100.0 and row["variant"] == "alpha=-2"
    paired = rb.paired_against({"x": greedy}, {"x": {"alpha=-2": biased}})
    assert [r["metric"] for r in paired] == ["cer", "exact"]
    assert all(0 <= r["p_adjusted"] <= 1 for r in paired)
    assert set(rb.summary({"x": {"greedy": greedy}})["x"]["greedy"]) >= {
        "line_accuracy",
        "intervals",
        "stats",
    }
