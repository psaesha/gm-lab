"""
Statistics for shares of seeds (standard library only)
------------------------------------------------------
Pinned to MAIS #19's own printed numbers (plan fact V15). No scipy.

- Z_95: the two-sided 95% normal quantile, 1.959963984540054.
- wilson_interval(k, n, z=Z_95) -> (low, high): Wilson score interval for k of n, in [0, 1].
- binomial_test_two_sided(k, n, p) -> float: exact two-sided binomial p-value: the total
  probability of every outcome no more likely than k (relative tolerance 1e−7, as scipy).
  Computed in log space, so n in the hundreds of thousands is fine.
- fisher_exact_two_sided(a, b, c, d) -> float: exact two-sided Fisher p-value for the 2×2
  table [[a, b], [c, d]], with exact integers (relative tolerance 1e−7).
- holm_adjust(p_values) -> list[float]: Holm step-down adjusted p-values, in input order,
  monotone and capped at 1.
- holm_threshold(rank, family_size, alpha): the raw-p threshold α/(m − rank + 1) of the
  rank-th smallest p (rank from 1).
- normal_two_sided_p(z) -> float: P(|N(0, 1)| ≥ |z|).
- normal_quantile_two_sided(p) -> float: the z with normal_two_sided_p(z) = p.
- clustered_mean_and_se(indicators (cells, seeds)) -> (mean, se): averages each seed index
  over the cells, then the mean and standard error of those per-index averages. Exact under
  any correlation between cells that share a seed index (paired starts), and equal to the
  usual one-cell standard error when every cell is identical.
- independent_cells_se(rates, n_per_cell) -> float: √(Σ q_c(1 − q_c)/n)/C, the standard error
  of a mean over C independent cells of n seeds each (MAIS #19's design).
- aggregate_z(indicators, theirs, n_theirs_per_cell) -> AggregateComparison: ours vs a
  published mean over the same cells, z = (ours − theirs)/√(SE_ours² + SE_theirs²), where
  SE_theirs uses our per-cell rates as plug-ins.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

Z_95 = 1.959963984540054
RELATIVE_TOLERANCE = 1e-7


@dataclass(frozen=True)
class AggregateComparison:
    ours: float
    se_ours: float
    theirs: float
    se_theirs: float
    z: float
    p: float


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for k of n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _log_binomial_pmf(i: int, n: int, log_p: float, log_q: float) -> float:
    log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    left = i * log_p if i else 0.0
    right = (n - i) * log_q if n - i else 0.0
    return log_comb + left + right


def binomial_test_two_sided(k: int, n: int, p: float | Fraction) -> float:
    """Exact two-sided binomial p-value for k successes in n trials at success rate p."""
    if n <= 0 or not 0 <= k <= n or not 0 <= p <= 1:
        raise ValueError(f"need 0 <= k <= n, n > 0, 0 <= p <= 1; got k={k}, n={n}, p={p}")
    if p in (0, 1):
        return 1.0 if k == (0 if p == 0 else n) else 0.0
    log_p, log_q = math.log(p), math.log1p(-float(p))
    observed = _log_binomial_pmf(k, n, log_p, log_q)
    cutoff = observed + math.log1p(RELATIVE_TOLERANCE)
    logs = [_log_binomial_pmf(i, n, log_p, log_q) for i in range(n + 1)]
    kept = [v for v in logs if v <= cutoff]
    top = max(kept)
    return min(1.0, math.exp(top) * math.fsum(math.exp(v - top) for v in kept))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher p-value for [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")
    row1, row2, col1 = a + b, c + d, a + c
    n = row1 + row2
    low, high = max(0, col1 - row2), min(row1, col1)
    weights = {x: math.comb(row1, x) * math.comb(row2, col1 - x) for x in range(low, high + 1)}
    observed = weights[a]
    scale = round(1 / RELATIVE_TOLERANCE)
    kept = sum(w for w in weights.values() if w * scale <= observed * (scale + 1))
    return min(1.0, float(Fraction(kept, math.comb(n, col1))))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def holm_threshold(rank: int, family_size: int, alpha: float) -> float:
    """The raw-p threshold of the rank-th smallest p (rank counted from 1)."""
    return alpha / (family_size - rank + 1)


def normal_two_sided_p(z: float) -> float:
    """P(|N(0, 1)| ≥ |z|)."""
    return math.erfc(abs(z) / math.sqrt(2))


def normal_quantile_two_sided(p: float) -> float:
    """The z ≥ 0 with P(|N(0, 1)| ≥ z) = p, by bisection."""
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    low, high = 0.0, 40.0
    for _ in range(200):
        mid = (low + high) / 2
        if normal_two_sided_p(mid) > p:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def clustered_mean_and_se(indicators: np.ndarray) -> tuple[float, float]:
    """Mean over every (cell, seed), and its SE from the per-seed-index averages."""
    per_index = np.asarray(indicators, dtype=np.float64).mean(axis=0)
    n = per_index.shape[0]
    if n < 2:
        raise ValueError("need at least two seed indices")
    return float(per_index.mean()), float(per_index.std(ddof=1) / math.sqrt(n))


def independent_cells_se(rates: Sequence[float], n_per_cell: int) -> float:
    """SE of a mean over independent cells of n_per_cell seeds each."""
    values = np.asarray(rates, dtype=np.float64)
    return float(math.sqrt(float((values * (1 - values)).sum()) / n_per_cell) / values.shape[0])


def aggregate_z(
    indicators: np.ndarray, theirs: float, n_theirs_per_cell: int
) -> AggregateComparison:
    """Our mean over (cells, seeds) against a published mean over the same cells."""
    ours, se_ours = clustered_mean_and_se(indicators)
    rates = np.asarray(indicators, dtype=np.float64).mean(axis=1)
    se_theirs = independent_cells_se(rates.tolist(), n_theirs_per_cell)
    combined = math.sqrt(se_ours**2 + se_theirs**2)
    z = (ours - theirs) / combined if combined > 0 else (0.0 if ours == theirs else math.inf)
    return AggregateComparison(ours, se_ours, theirs, se_theirs, z, normal_two_sided_p(z))
