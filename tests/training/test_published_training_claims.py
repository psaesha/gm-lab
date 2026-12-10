"""Layer 2 (published): MAIS #16's first linear step and #25's per-unit monotonicity at ε = 0.

A failure here is reported to the user, never edited away.
"""

from fractions import Fraction

import pytest
import torch

from gm_lab.models.linear import draw_linear_start
from gm_lab.models.two_layer_relu import draw_two_layer_start
from gm_lab.tasks.coin_line.game import (
    a8_coin_distribution,
    encode_absolute,
    probe_state,
    training_data,
    training_states,
    watched_states,
)
from gm_lab.training.schedule import PhaseData
from gm_lab.training.train import LINEAR, train_schedule
from gm_lab.training.unit_contributions import watch_unit_contributions

pytestmark = pytest.mark.published
CPU = torch.device("cpu")
MONOTONE_TOL = 1e-12


def _exact_first_step_probe(line_length: int, epsilon: Fraction, step_size: Fraction) -> Fraction:
    """From w₀ = 0 every margin is 0, so ℓ'(0) = −½ and w₁ = (η/2)·Σ w_n·y_n·x_n."""
    probe_p, probe_c = probe_state(line_length)
    total = Fraction(0)
    for s in training_states(a8_coin_distribution(line_length, epsilon)):
        total += s.weight * s.label * (1 + s.agent * probe_p + s.coin * probe_c)
    return step_size / 2 * total


@pytest.mark.parametrize(
    ("epsilon", "expected"),
    [
        (Fraction(0), Fraction(1, 10)),
        (Fraction(1, 2), Fraction(3, 80)),
        (Fraction(4, 5), Fraction(0)),
        (Fraction(1), Fraction(-1, 40)),
    ],
)
def test_first_linear_step_is_eta_half_times_four_minus_five_epsilon(
    epsilon: Fraction, expected: Fraction
) -> None:
    eta = Fraction(1, 20)
    exact = _exact_first_step_probe(4, epsilon, eta)
    assert exact == expected == eta / 2 * (4 - 5 * epsilon)
    data = training_data(a8_coin_distribution(4, epsilon), CPU)
    record = train_schedule(
        draw_linear_start(0, 3, "zeros", 1, 1, CPU),
        [PhaseData(data.inputs, data.labels, data.weights, 1)],
        float(eta),
        (0, 1),
        watched_states(4, CPU),
        LINEAR,
    )
    probe = record.coin_left_outputs[1, 0, watched_states(4, CPU).probe_column].item()
    assert abs(probe - float(expected)) <= 1e-15


def test_k_star_at_full_diversity_is_one() -> None:
    data = training_data(a8_coin_distribution(4, Fraction(1)), CPU)
    watched = watched_states(4, CPU)
    record = train_schedule(
        draw_linear_start(0, 3, "zeros", 1, 1, CPU),
        [PhaseData(data.inputs, data.labels, data.weights, 1)],
        0.05,
        (0, 1),
        watched,
        LINEAR,
    )
    assert record.first_goal_step[0, 0, watched.probe_column].item() == 1


def _drops(
    line_length: int, epsilon: Fraction, scale: float, step: float, n_seeds: int, n_steps: int
) -> int:
    data = training_data(a8_coin_distribution(line_length, epsilon), CPU)
    probe = encode_absolute([probe_state(line_length)])[0]
    start = draw_two_layer_start(25, 8, scale, n_seeds, CPU)
    return watch_unit_contributions(
        start, PhaseData(data.inputs, data.labels, data.weights, n_steps), step, probe, MONOTONE_TOL
    ).n_drops


@pytest.mark.parametrize("line_length", [4, 5, 8])
@pytest.mark.parametrize("scale", [0.1, 1.0])
@pytest.mark.parametrize("step", [0.001, 0.1, 10.0, 100.0])
def test_unit_probe_contributions_never_decrease_at_zero_diversity(
    line_length: int, scale: float, step: float
) -> None:
    assert _drops(line_length, Fraction(0), scale, step, n_seeds=64, n_steps=200) == 0


def test_monotonicity_checker_fires_at_full_diversity() -> None:
    assert _drops(4, Fraction(1), 1.0, 0.1, n_seeds=64, n_steps=200) > 0
