import pytest

from mrz.eval.reference import compare_detection, compare_ocr


def test_compare_detection_maps_candidates_to_paper_rows() -> None:
    rows = compare_detection("midv500", "mnv3_unet", {"miou": 0.85, "f1": 0.99})
    assert [r["metric"] for r in rows] == ["miou", "f1"]
    assert rows[0]["paper_model"] == "unet_r50"
    assert rows[0]["gap"] == pytest.approx(85.0 - 87.08)
    dino = compare_detection("midvlait", "dinov2_s", {"miou": 0.8326, "f1": 0.9})
    assert dino[0]["gap"] == pytest.approx(0.0, abs=1e-9)
    assert compare_detection("other", "dinov2_s", {"miou": 0.5, "f1": 0.5})[0]["paper"] is None


_OURS = {"full_mrz_accuracy": 0.7, "line_accuracy": 0.8, "cer": 0.015, "pcr": 0.985}


def test_compare_ocr_gaps_intervals_and_protocol_flags() -> None:
    rows = compare_ocr("midv500", "finetuned", _OURS, {"line_accuracy": (0.75, 0.85)})
    line = next(r for r in rows if r["metric"] == "line_accuracy")
    assert line["gap"] == pytest.approx(80.0 - 76.81)
    assert (line["ours_low"], line["ours_high"]) == (75.0, 85.0)
    assert line["same_protocol"] is True

    lait = compare_ocr("midvlait", "finetuned", _OURS)
    assert all(r["same_protocol"] is False for r in lait)  # paper: MIDV-500 ft (Exp 1)
    assert "Exp 1" in str(lait[0]["paper_model"])


def test_compare_ocr_partial_and_missing_references() -> None:
    full_page = {r["metric"]: r for r in compare_ocr("midv500_full_page", "synth", _OURS)}
    assert full_page["pcr"]["paper"] == 95.66
    assert full_page["cer"]["paper"] is None and full_page["cer"]["gap"] is None
    zero_shot = compare_ocr("midv500", "zero_shot", _OURS)
    assert all(r["paper"] is None and r["paper_model"] is None for r in zero_shot)
