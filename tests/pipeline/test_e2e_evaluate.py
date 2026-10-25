from pathlib import Path

import cv2
import numpy as np
import pytest

from mrz.data.schema import ManifestRecord
from mrz.eval import reference
from mrz.pipeline import evaluate as e2e
from mrz.pipeline.pipeline import MrzReading, StageTimes

GT = ["AAAA", "BBBB"]


def _pred(image_id: str, doc_id: str, pred: list[str], **kw: object) -> e2e.E2EPrediction:
    record = _record(image_id, doc_id)
    reading = MrzReading(lines=tuple(pred), candidate="quad", **kw)  # type: ignore[arg-type]
    return e2e._prediction(record, reading)


def _record(image_id: str, doc_id: str, path: str = "x.jpg") -> ManifestRecord:
    quad = ((0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0))
    return ManifestRecord.model_validate(
        {
            "image_id": image_id,
            "dataset": "midv500",
            "image_path": path,
            "image_width": 64,
            "image_height": 32,
            "doc_id": doc_id,
            "doc_type": "t",
            "capture": "frame",
            "mrz_format": None,
            "doc_quad": quad,
            "mrz_quad": quad,
            "lines": [{"text": t, "quad": quad, "cut_off": False} for t in GT],
            "flags": {
                "doc_fully_visible": True,
                "any_line_cut": False,
                "format_ok": True,
                "checks_ok": True,
            },
        }
    )


def test_prediction_scores_one_image() -> None:
    p = _pred("a", "d1", ["AAAA", "BBXB"], valid=False)
    assert p.cer == pytest.approx(1 / 8) and p.line_accuracy == 0.5 and not p.exact


def test_score_hand_computed() -> None:
    preds = [
        _pred("a", "d1", GT, valid=True),  # exact
        _pred("b", "d1", ["AAAA", "BBXB"]),  # 1 of 8 chars wrong, 1 of 2 lines
        _pred("c", "d2", []),  # nothing read: CER 1
    ]
    times = StageTimes(images=3, ocr_lines=8, fallbacks=1)
    result = e2e.score(preds, times, wall_seconds=1.5)
    head = result.headline()
    assert head["full_mrz_accuracy"] == pytest.approx(1 / 3)
    assert head["line_accuracy"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert head["cer"] == pytest.approx((0 + 1 / 8 + 1) / 3)
    assert result.metrics.line_accuracy == pytest.approx(3 / 6)
    assert result.metrics.cer == pytest.approx(9 / 24)
    assert result.detection_quality == pytest.approx(2 / 3)
    assert result.outcomes["valid_rate"] == pytest.approx(1 / 3)
    assert result.outcomes["no_reading_rate"] == pytest.approx(1 / 3)
    assert result.outcomes["fallback_rate"] == pytest.approx(1 / 3)
    assert result.outcomes["ocr_lines_per_image"] == pytest.approx(8 / 3)
    assert result.timing["images_per_s"] == pytest.approx(2.0)
    low, high = result.intervals["full_mrz_accuracy"]
    assert 0.0 <= low <= 1 / 3 <= high <= 0.5 + 1e-9  # documents score 1/2 and 0


def test_score_rejects_empty() -> None:
    with pytest.raises(ValueError):
        e2e.score([])


def test_predictions_round_trip(tmp_path: Path) -> None:
    preds = [_pred("a", "d1", GT), _pred("b", "d2", ["AAAA"])]
    e2e.write_predictions(preds, tmp_path / "p.jsonl")
    assert e2e.read_predictions(tmp_path / "p.jsonl") == preds


def test_paired_comparison() -> None:
    a = {"midv500": [_pred(str(i), "d", GT) for i in range(8)]}
    b = {"midv500": [_pred(str(i), "d", ["AAAA", "XXXX"]) for i in range(8)]}
    rows = e2e.paired_comparison(a, b)
    assert [r["metric"] for r in rows] == list(e2e.PAIRED_METRICS)
    cer = rows[0]
    assert cer["mean_a"] == 0.0 and cer["mean_b"] == 0.5
    assert float(cer["p_value"]) < 0.05 and float(cer["p_adjusted"]) >= float(cer["p_value"])
    with pytest.raises(ValueError):
        e2e.paired_comparison(a, {"midv500": b["midv500"][:-1]})


def test_predict_records_reads_files_in_batches(tmp_path: Path) -> None:
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((32, 64, 3), i, np.uint8))
    records = [_record(f"img{i}", "d", f"{i}.png") for i in range(5)]

    class Echo:
        """Reports each image's pixel value as its first line."""

        def read_many(self, images: list[np.ndarray], times: StageTimes) -> list[MrzReading]:
            times.images += len(images)
            return [MrzReading(lines=(str(int(im[0, 0, 0])),)) for im in images]

    preds, times, wall = e2e.predict_records(Echo(), records, tmp_path, batch_size=2)  # type: ignore[arg-type]
    assert [p.pred for p in preds] == [[str(i)] for i in range(5)]
    assert times.images == 5 and wall > 0 and "load_wait" in times.seconds


def test_compare_e2e_rows() -> None:
    rows = reference.compare_e2e(
        "midvlait", "mnv3_unet", {"full_mrz_accuracy": 0.9, "line_accuracy": 0.95, "cer": 0.002}
    )
    assert [r["metric"] for r in rows] == ["full_mrz_accuracy", "line_accuracy", "cer"]
    assert rows[0]["paper_model"] == "unet_r50" and rows[0]["paper"] == 86.77
    assert rows[0]["gap"] == pytest.approx(3.23)
