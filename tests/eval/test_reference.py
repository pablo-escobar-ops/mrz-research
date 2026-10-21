import pytest

from mrz.eval.reference import compare_detection


def test_compare_detection_maps_candidates_to_paper_rows() -> None:
    rows = compare_detection("midv500", "mnv3_unet", {"miou": 0.85, "f1": 0.99})
    assert [r["metric"] for r in rows] == ["miou", "f1"]
    assert rows[0]["paper_model"] == "unet_r50"
    assert rows[0]["gap"] == pytest.approx(85.0 - 87.08)
    dino = compare_detection("midvlait", "dinov2_s", {"miou": 0.8326, "f1": 0.9})
    assert dino[0]["gap"] == pytest.approx(0.0, abs=1e-9)
    assert compare_detection("other", "dinov2_s", {"miou": 0.5, "f1": 0.5})[0]["paper"] is None
