import pytest

from mrz.eval.stats import benjamini_hochberg, cluster_bootstrap_ci, paired_wilcoxon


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


def test_cluster_bootstrap_ci_identical_clusters_is_degenerate() -> None:
    low, high = cluster_bootstrap_ci([3, 3, 3], [4, 4, 4], n_resamples=200)
    assert low == pytest.approx(0.75) and high == pytest.approx(0.75)


def test_cluster_bootstrap_ci_brackets_ratio_and_is_seeded() -> None:
    num, den = [10, 0, 5, 9], [10, 10, 10, 10]  # ratio of sums 24/40 = 0.6
    low, high = cluster_bootstrap_ci(num, den, n_resamples=500, seed=1)
    assert 0.0 <= low < 0.6 < high <= 1.0
    assert cluster_bootstrap_ci(num, den, n_resamples=500, seed=1) == (low, high)


def test_cluster_bootstrap_ci_edge_cases() -> None:
    low, high = cluster_bootstrap_ci([0, 0], [0, 0])
    assert low != low and high != high  # nan: nothing to estimate
    with pytest.raises(ValueError):
        cluster_bootstrap_ci([], [])
