"""Paired significance testing (paper, Sec. II-F): Wilcoxon signed-rank + Benjamini-Hochberg."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class PairedTestResult:
    """Outcome of a two-sided paired Wilcoxon signed-rank test."""

    statistic: float
    p_value: float
    n_pairs: int
    mean_difference: float  # mean(a - b)


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> PairedTestResult:
    """Two-sided paired Wilcoxon signed-rank test on per-sample scores of two systems.

    Zero differences are handled with the ``"zsplit"`` method (NOT IN PAPER), which keeps all
    pairs in the ranking. If every difference is zero the systems are identical: p = 1.

    Raises:
        ValueError: if the inputs differ in length or are empty.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("need two non-empty score sequences of equal length")
    diff = x - y
    if not np.any(diff):
        return PairedTestResult(0.0, 1.0, int(x.size), 0.0)
    result = stats.wilcoxon(x, y, zero_method="zsplit", alternative="two-sided")
    return PairedTestResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_pairs=int(x.size),
        mean_difference=float(diff.mean()),
    )


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (FDR), returned in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = np.clip(adjusted_sorted, 0.0, 1.0)
    return [float(v) for v in adjusted]


def cluster_bootstrap_ci(
    numerators: Sequence[float],
    denominators: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval of a ratio ``sum(num) / sum(den)``, resampling clusters.

    Each entry is one cluster (e.g. one physical document with all its frames). Frames of a
    document are strongly correlated, so resampling documents rather than lines gives an honest
    interval when a test set holds only a few dozen documents (NOT IN PAPER).

    Returns:
        ``(low, high)``; ``(nan, nan)`` if no cluster has a positive denominator.

    Raises:
        ValueError: if the inputs differ in length or are empty.
    """
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    if num.shape != den.shape or num.size == 0:
        raise ValueError("need two non-empty sequences of equal length")
    if not den.sum() > 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, num.size, size=(n_resamples, num.size))
    totals = den[picks].sum(axis=1)
    valid = totals > 0
    ratios = num[picks].sum(axis=1)[valid] / totals[valid]
    alpha = (1.0 - confidence) / 2
    low, high = np.quantile(ratios, [alpha, 1.0 - alpha])
    return float(low), float(high)
