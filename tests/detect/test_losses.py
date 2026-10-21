import pytest

torch = pytest.importorskip("torch")

from mrz.detect.losses import BceDiceLoss, LossConfig  # noqa: E402


def _target() -> torch.Tensor:
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:8, 2:14] = 1
    return target


def test_confident_correct_prediction_has_near_zero_loss() -> None:
    target = _target()
    logits = (target * 2 - 1) * 20
    assert BceDiceLoss()(logits, target).item() < 1e-3


def test_empty_target_and_empty_prediction_cost_nothing() -> None:
    target = torch.zeros(1, 1, 8, 8)
    assert BceDiceLoss()(torch.full_like(target, -20.0), target).item() < 1e-3


def test_pos_weight_penalises_missed_foreground_more() -> None:
    target = _target()
    missed = torch.full_like(target, -3.0)  # predicts background everywhere
    plain = BceDiceLoss(LossConfig(pos_weight=1.0, dice_weight=0.0))(missed, target)
    weighted = BceDiceLoss(LossConfig(pos_weight=3.0, dice_weight=0.0))(missed, target)
    assert weighted.item() > 2 * plain.item()


def test_dice_term_is_bounded_by_its_weight() -> None:
    target = _target()
    loss = BceDiceLoss(LossConfig(pos_weight=1.0, dice_weight=1.0))
    bce_only = BceDiceLoss(LossConfig(pos_weight=1.0, dice_weight=0.0))
    logits = torch.randn_like(target)
    assert 0.0 <= (loss(logits, target) - bce_only(logits, target)).item() <= 1.0
