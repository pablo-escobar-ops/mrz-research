import numpy as np
import pytest

pytest.importorskip("torch")

from mrz.detect.qa import overlay


def test_overlay_colours_target_prediction_and_overlap() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    target = np.zeros((4, 4), np.uint8)
    target[:2] = 1
    pred = np.zeros((4, 4), bool)
    pred[1:3] = True
    out = overlay(image, target, pred, alpha=1.0)  # BGR
    assert out[0, 0].tolist() == [0, 255, 0]  # target only: green
    assert out[1, 0].tolist() == [0, 255, 255]  # both: yellow
    assert out[2, 0].tolist() == [0, 0, 255]  # prediction only: red
    assert out[3, 0].tolist() == [0, 0, 0]
