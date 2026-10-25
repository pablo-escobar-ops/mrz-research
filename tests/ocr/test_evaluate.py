"""Grouping, complete-document rule, per-document scores and intervals of OCR test results."""

import pytest

pytest.importorskip("torch")

from mrz.ocr.evaluate import (
    CropPrediction,
    bootstrap_intervals,
    is_complete,
    per_document,
    summarize_predictions,
)

L1, L2 = "P<UTOERIKSSON<<ANNA<MARIA" + "<" * 19, "L898902C36UTO7408122F1204159ZE184226B<<<<<10"


def _pred(image: str, doc: str, index: int, text: str, prediction: str) -> CropPrediction:
    return CropPrediction(f"{image}#{index}", image, doc, index, text, prediction, 1.0)


def _preds() -> list[CropPrediction]:
    return [
        _pred("a", "d1", 0, L1, L1),
        _pred("a", "d1", 1, L2, L2),  # a: complete, exact
        _pred("b", "d1", 1, L2, L2),  # b: line 0 cut off -> incomplete, but its line is exact
        _pred("c", "d2", 0, L1, L1),
        _pred("c", "d2", 1, L2, L2[:-1] + "X"),  # c: complete, one substitution
    ]


def test_full_mrz_counts_only_complete_images() -> None:
    m = summarize_predictions(_preds())
    assert m.n_lines == 5
    assert m.line_accuracy == pytest.approx(4 / 5)
    assert m.cer == pytest.approx(1 / (5 * 44))
    assert m.n_documents == 2  # a and c; b is not a full MRZ
    assert m.full_mrz_accuracy == pytest.approx(1 / 2)  # would be 2/3 if b counted


def test_is_complete() -> None:
    a = [p for p in _preds() if p.image_id == "a"]
    assert is_complete(a)
    assert not is_complete([p for p in _preds() if p.image_id == "b"])
    assert not is_complete([a[0], a[0]])  # wrong line indices
    assert not is_complete([_pred("x", "d", 0, "TOO<SHORT", "TOO<SHORT")])


def test_per_document_worst_first() -> None:
    d2, d1 = per_document(_preds())
    assert (d2.doc_id, d2.n_images, d2.n_complete_images, d2.line_accuracy) == ("d2", 1, 1, 0.5)
    assert d2.full_mrz_accuracy == 0.0
    assert (d1.doc_id, d1.n_images, d1.n_complete_images, d1.n_lines) == ("d1", 2, 1, 3)
    assert d1.full_mrz_accuracy == 1.0 and d1.cer == 0.0


def test_bootstrap_intervals_bracket_point_estimates() -> None:
    preds = _preds()
    m = summarize_predictions(preds)
    intervals = bootstrap_intervals(preds, n_resamples=300)
    assert set(intervals) == {"line_accuracy", "cer", "pcr", "full_mrz_accuracy"}
    for metric, (low, high) in intervals.items():
        assert low <= getattr(m, metric) <= high
    assert intervals["full_mrz_accuracy"] == (0.0, 1.0)  # two documents: 0/1 or 1/1 each
