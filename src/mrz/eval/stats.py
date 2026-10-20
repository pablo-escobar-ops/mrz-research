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
