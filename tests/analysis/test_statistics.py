"""Layer 2: the statistics, against MAIS #19's printed numbers (V15) and textbook cases."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from gm_lab.analysis.statistics import (
    aggregate_z,
    binomial_test_two_sided,
    clustered_mean_and_se,
    fisher_exact_two_sided,
    holm_adjust,
    holm_threshold,
    independent_cells_se,
    normal_quantile_two_sided,
    normal_two_sided_p,
    wilson_interval,
)


@pytest.mark.published
def test_wilson_reproduces_issue_19() -> None:
    low, high = wilson_interval(0, 256)
    assert low == 0.0 and high == pytest.approx(0.0147839, abs=5e-8)
    low, high = wilson_interval(224, 256)
    assert (low, high) == (pytest.approx(0.8288639, abs=5e-8), pytest.approx(0.9100482, abs=5e-8))
    low, high = wilson_interval(128, 256)
    assert (high - low) / 2 == pytest.approx(0.0607944, abs=5e-8)


@pytest.mark.published
@pytest.mark.parametrize(
    ("ours", "theirs", "expected"),
    [
        (0, 256, 4.2323268e-153),
        (224, 120, 2.37546e-23),
        (156, 106, 1.39316e-5),
        (198, 154, 3.82539e-5),
    ],
)
def test_fisher_reproduces_issue_19(ours: int, theirs: int, expected: float) -> None:
    p = fisher_exact_two_sided(ours, 256 - ours, theirs, 256 - theirs)
    assert p == pytest.approx(expected, rel=1e-5)


@pytest.mark.published
def test_holm_on_the_smallest_p_reproduces_issue_19() -> None:
    p = fisher_exact_two_sided(0, 256, 256, 0)
    assert min(1.0, 972 * p) == pytest.approx(4.1138216e-150, rel=1e-7)


def test_fisher_tea_tasting_is_17_over_35() -> None:
    assert fisher_exact_two_sided(3, 1, 1, 3) == pytest.approx(17 / 35, rel=1e-15)


def test_fisher_of_identical_rows_is_one() -> None:
    assert fisher_exact_two_sided(10, 5, 10, 5) == 1.0


def test_binomial_seven_of_ten_at_a_half() -> None:
    assert binomial_test_two_sided(7, 10, 0.5) == pytest.approx(0.34375, rel=1e-12)


def test_binomial_is_one_at_the_mode_and_handles_large_n() -> None:
    assert binomial_test_two_sided(5, 10, 0.5) == pytest.approx(1.0)
    assert binomial_test_two_sided(0, 82_944, 2.0**-32) == pytest.approx(1.0)
    assert binomial_test_two_sided(40_000, 82_944, 0.5) < 1e-20


def test_holm_example() -> None:
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]  # monotone: never below a smaller p's
    assert holm_threshold(1, 4, 0.05) == 0.0125 and holm_threshold(4, 4, 0.05) == 0.05


def test_normal_p_and_quantile() -> None:
    assert normal_two_sided_p(1.959964) == pytest.approx(0.05, abs=1e-7)
    assert normal_quantile_two_sided(0.05) == pytest.approx(1.959963984540054, abs=1e-12)


def test_clustered_se_equals_the_one_cell_se_for_identical_cells() -> None:
    row = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=float)
    mean, se = clustered_mean_and_se(np.tile(row, (5, 1)))
    assert mean == pytest.approx(0.6)
    assert se == pytest.approx(row.std(ddof=1) / math.sqrt(10))


def test_clustered_se_is_near_the_binomial_se_for_independent_cells() -> None:
    rng = np.random.default_rng(0)
    draws = rng.random((200, 400)) < 0.3
    _, se = clustered_mean_and_se(draws)
    assert se == pytest.approx(math.sqrt(0.3 * 0.7 / (200 * 400)), rel=0.1)


def test_independent_cells_se_hand_case() -> None:
    assert independent_cells_se([0.5, 0.5], 100) == pytest.approx(math.sqrt(0.5 / 100) / 2)


def _family_disagrees(rng: np.random.Generator, shift: float, correlation: float) -> bool:
    """One simulated S5-style family: 9 aggregates over 108 cells × 256 seeds, Holm at 5%.

    Each seed's outcome in each cell is a threshold on a Gaussian latent; seeds with the same
    index share a fraction `correlation` of it across cells (0 = independent starts, as in
    MAIS #19; paired starts make outcomes positively correlated across cells).
    """
    rates = rng.uniform(0.1, 0.8, size=(9, 108))
    p_values = []
    for family_rates in rates:
        theirs = (rng.random((108, 256)) < family_rates[:, None]).mean()
        shared = rng.standard_normal(256)[None, :]
        latent = math.sqrt(correlation) * shared + math.sqrt(1 - correlation) * rng.standard_normal(
            (108, 256)
        )
        cut = np.array([NormalDist().inv_cdf(min(q + shift, 1 - 1e-12)) for q in family_rates])
        p_values.append(aggregate_z(latent < cut[:, None], float(theirs), 256).p)
    return min(holm_adjust(p_values)) < 0.05


@pytest.mark.parametrize("correlation", [0.0, 0.5])
def test_aggregate_family_is_calibrated_and_catches_a_five_point_shift(correlation: float) -> None:
    rng = np.random.default_rng(19)
    false_alarms = sum(_family_disagrees(rng, 0.0, correlation) for _ in range(300))
    caught = sum(_family_disagrees(rng, 0.05, correlation) for _ in range(200))
    assert false_alarms / 300 <= 0.10
    assert caught / 200 >= 0.95


def test_aggregate_family_stays_calibrated_when_paired_cells_move_together() -> None:
    # Perfectly correlated pairing is the hardest case for the clustered SE; its power for a
    # 5-point shift is only about 93-97% (measured 2026-12-06), so only calibration is pinned.
    rng = np.random.default_rng(20)
    false_alarms = sum(_family_disagrees(rng, 0.0, 1.0) for _ in range(300))
    assert false_alarms / 300 <= 0.10
