import pytest

from mrz.eval.stats import benjamini_hochberg, paired_wilcoxon


def test_benjamini_hochberg_hand_computed() -> None:
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([0.9, 0.95]) == pytest.approx([0.95, 0.95])


def test_paired_wilcoxon_identical_systems() -> None:
    result = paired_wilcoxon([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert result.p_value == 1.0
    assert result.n_pairs == 3


def test_paired_wilcoxon_detects_consistent_shift() -> None:
    a = [i / 100 for i in range(30)]
    b = [x + 0.05 + (i % 3) * 0.001 for i, x in enumerate(a)]
    result = paired_wilcoxon(a, b)
    assert result.p_value < 1e-4
    assert result.mean_difference < 0


def test_paired_wilcoxon_validates_input() -> None:
    with pytest.raises(ValueError):
        paired_wilcoxon([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_wilcoxon([], [])
