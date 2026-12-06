"""Layer 2: dead units — the exact one-unit probability and the per-seed count."""

import math
from fractions import Fraction

import pytest
import torch

from gm_lab.readouts.dead_units import count_dead_units, dead_unit_probability
from gm_lab.tasks.coin_line.game import (
    CoinDistribution,
    a8_coin_distribution,
    corrective_states,
    encode_absolute,
    training_states,
)

MONTE_CARLO_UNITS = 2**20


def _training_inputs(dist: CoinDistribution) -> torch.Tensor:
    return encode_absolute([(s.agent, s.coin) for s in training_states(dist)])


def _monte_carlo(inputs: torch.Tensor, seed: int) -> tuple[float, float]:
    gen = torch.Generator().manual_seed(seed)
    units = torch.randn(MONTE_CARLO_UNITS, 3, generator=gen, dtype=torch.float64)
    dead = ((units @ inputs.T) <= 0).all(dim=1).double()
    share = dead.mean().item()
    return share, math.sqrt(share * (1 - share) / MONTE_CARLO_UNITS)


@pytest.mark.parametrize("line_length", [4, 8, 16])
@pytest.mark.parametrize("epsilon", [Fraction(0), Fraction(1, 2)])
def test_exact_probability_matches_monte_carlo(line_length: int, epsilon: Fraction) -> None:
    inputs = _training_inputs(a8_coin_distribution(line_length, epsilon))
    exact = dead_unit_probability(inputs)
    share, se = _monte_carlo(inputs, seed=line_length * 10 + int(epsilon * 2))
    assert abs(exact - share) < 5 * se


def test_exact_probability_matches_monte_carlo_on_the_smoke_coin_weights_support() -> None:
    weights = tuple(Fraction(x) for x in ("0", "1/2", "0", "0", "1/2"))
    inputs = _training_inputs(CoinDistribution(4, weights))
    exact = dead_unit_probability(inputs)
    share, se = _monte_carlo(inputs, seed=99)
    assert abs(exact - share) < 5 * se


def test_one_input_kills_half_the_units() -> None:
    assert dead_unit_probability(encode_absolute([(2, 3)])) == 0.5


def test_corrective_support_is_the_same_for_every_positive_epsilon() -> None:
    a = dead_unit_probability(_training_inputs(a8_coin_distribution(8, Fraction(1, 200))))
    b = dead_unit_probability(encode_absolute(corrective_states(8)))
    assert a == pytest.approx(b, abs=1e-15)


def test_inputs_without_a_leading_one_are_refused() -> None:
    with pytest.raises(ValueError, match="starting with 1"):
        dead_unit_probability(torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64))


def test_a_unit_dead_on_s_zero_but_alive_on_s_plus_is_counted_correctly_in_both() -> None:
    line_length = 4
    s_zero = encode_absolute([(p, line_length) for p in range(line_length)])
    s_plus = encode_absolute(corrective_states(line_length))
    # u = (0, 1, -1): u·x = p - c, which is < 0 on S_0 (p < L = c) but > 0 at e.g. (3, 1).
    u = torch.tensor([[[0.0, 1.0, -1.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)  # (S=1, m=2, 3)
    pre_zero = torch.einsum("nd,smd->snm", s_zero, u)
    pre_plus = torch.einsum("nd,smd->snm", s_plus, u)
    assert count_dead_units(pre_zero).tolist() == [1]
    assert count_dead_units(pre_plus).tolist() == [0]


def test_a_unit_exactly_at_zero_everywhere_counts_as_dead() -> None:
    pre = torch.zeros(2, 5, 3, dtype=torch.float64)
    pre[1, :, 0] = 1.0
    assert count_dead_units(pre).tolist() == [3, 2]
