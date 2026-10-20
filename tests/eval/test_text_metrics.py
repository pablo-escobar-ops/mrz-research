import pytest

from mrz.eval.text_metrics import (
    confusion_pairs,
    document_counts,
    levenshtein,
    line_counts,
    per_document_cer,
    summarize,
)


def test_levenshtein() -> None:
    assert levenshtein("ABC", "ABC") == 0
    assert levenshtein("ABC", "A5C") == 1
    assert levenshtein("", "ABC") == 3
    assert levenshtein("ABCD", "ABC") == 1


def test_line_counts_caps_pcr_at_line_length() -> None:
    counts = line_counts("XXXXXXXX", "AB")  # 8 edits on a 2-char line
    assert counts.edits == 8
    assert counts.capped_edits == 2
    assert counts.cer == pytest.approx(4.0)
    assert counts.pcr == pytest.approx(0.0)


def test_document_counts_handles_line_count_mismatch() -> None:
    missing = document_counts(["AAAA"], ["AAAA", "BBBB"])
    assert (missing.edits, missing.gt_chars, missing.correct_lines, missing.gt_lines) == (
        4,
        8,
        1,
        2,
    )
    extra = document_counts(["AAAA", "BBBB", "CC"], ["AAAA", "BBBB"])
    assert (extra.edits, extra.capped_edits, extra.gt_chars, extra.gt_lines) == (2, 0, 8, 2)


def test_summarize_hand_computed() -> None:
    gt = [["AAAA", "BBBB"], ["CCCC", "DDDD"]]
    pred = [["AAAA", "BBBB"], ["CCCX", "DDDD"]]
    m = summarize(pred, gt)
    assert m.n_documents == 2
    assert m.n_lines == 4
    assert m.full_mrz_accuracy == pytest.approx(0.5)
    assert m.line_accuracy == pytest.approx(0.75)
    assert m.cer == pytest.approx(1 / 16)
    assert m.pcr == pytest.approx(15 / 16)
    assert m.mean_document_line_accuracy == pytest.approx((1.0 + 0.5) / 2)
    assert m.mean_document_cer == pytest.approx((0 + 1 / 8) / 2)


def test_summarize_validates_input() -> None:
    with pytest.raises(ValueError):
        summarize([["A"]], [])
    with pytest.raises(ValueError):
        summarize([], [])


def test_per_document_cer() -> None:
    assert per_document_cer([["AB"], ["XY"]], [["AB"], ["AB"]]) == [0.0, 1.0]


def test_confusion_pairs_only_counts_near_misses() -> None:
    preds = ["5AB", "XXXXXX", "ABC"]
    gts = ["SAB", "ABCDEF", "ABC"]
    pairs = confusion_pairs(preds, gts)
    assert pairs == {("S", "5"): 1}
