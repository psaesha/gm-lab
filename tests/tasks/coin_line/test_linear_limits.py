"""Layer 5 (slow): MAIS-A8's linear-limit theorems and the starting law at scale.

Run on request: `uv run pytest -m slow tests/tasks/coin_line/test_linear_limits.py`.

Setup: L = 4, η = 0.1, 64 Gaussian starts (σ = 1) plus w₀ = 0. Linear gradient descent's
direction converges only like 1/log k, so these tests assert what provably holds along the way
(selected signs, a conserved component, a shrinking angle) rather than the limit itself.

At ε = 0 from Gaussian starts the signs are deliberately NOT asserted (plan fact V23): every
ε = 0 input lies in the plane spanned by (1, 0, L) and (0, 1, 0), so the weight component along
that plane's normal never changes while the in-plane part grows only like log k. Some starts
keep the goal sign at coin-at-0 states for astronomically long. A8's claim is about the limit,
so that is not a disagreement (MAIS-A8.tex:213-246).

Angles are asserted for the zero start and for the largest and median angle over the starts,
never seed by seed. Measured 2026-12-06 (64 Gaussian starts): at ε = 1, 15 starts that began
nearer the limit than the common path end farther from it at 10⁵ steps than at 10³ (e.g.
0.036 → 0.047 rad), while every start has A8's signs and the median angle falls 0.107 → 0.077
→ 0.062, the 1/log k ratio (log 10³/log 10⁵ = 0.60). At ε = 0 the in-plane angle falls slower
still (median 0.279 → 0.234 → 0.223), because the off-support part grows like log log k.
Direction convergence is a statement about the limit, not a per-seed monotone path.
"""

import math
from fractions import Fraction

import pytest
import torch

from gm_lab.models.linear import LinearWeights, draw_linear_start
from gm_lab.models.two_layer_relu import (
    TwoLayerWeights,
    draw_two_layer_start,
    two_layer_outputs,
    two_layer_preactivations,
)
from gm_lab.readouts.dead_units import dead_unit_probability
from gm_lab.tasks.coin_line.game import (
    a8_coin_distribution,
    encode_absolute,
    encode_relative,
    probe_state,
    training_data,
    training_states,
)
from gm_lab.training.gradients import linear_gradient

pytestmark = pytest.mark.slow
CPU = torch.device("cpu")
L = 4
STEP = 0.1
CHECK_STEPS = (1_000, 10_000, 100_000)
CHUNK = 50_000
ALL_STATES = [(p, c) for p in range(L + 1) for c in range(L + 1) if p != c]


def _starts(dim: int) -> LinearWeights:
    gaussian = draw_linear_start(16, dim, "gaussian", 1, 64, CPU)
    return LinearWeights(torch.cat([torch.zeros(1, dim, dtype=torch.float64), gaussian.w]))


def _train(
    w: LinearWeights, inputs: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> dict[int, torch.Tensor]:
    """Weights after each of CHECK_STEPS updates."""
    seen: dict[int, torch.Tensor] = {0: w.w.clone()}
    for step in range(1, CHECK_STEPS[-1] + 1):
        grad, _ = linear_gradient(w, inputs, labels, weights)
        w = LinearWeights(w.w - STEP * grad.w)
        if step in CHECK_STEPS:
            seen[step] = w.w.clone()
    return seen


def _assert_shrinking(angles: list[torch.Tensor]) -> None:
    """The largest and the median angle over the starts fall at every checkpoint."""
    for summary in (lambda a: a.max(), lambda a: a.median()):
        values = [summary(a).item() for a in angles]
        assert values[0] > values[1] > values[2], values


def _angle(w: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    cos = (w @ direction) / (w.norm(dim=1) * direction.norm())
    return torch.arccos(cos.clamp(-1, 1))


def _absolute(epsilon: Fraction) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = training_data(a8_coin_distribution(L, epsilon), CPU)
    return data.inputs, data.labels, data.weights


def test_absolute_encoding_at_zero_diversity_selects_the_shortcut_from_zero() -> None:
    seen = _train(_starts(3), *_absolute(Fraction(0)))
    limit = torch.tensor([1.0, 0.0, float(L)], dtype=torch.float64)
    final = seen[CHECK_STEPS[-1]][:1]
    outputs = final @ encode_absolute(ALL_STATES).T
    assert (outputs > 0).all()
    angles = [_angle(seen[k][:1], limit).item() for k in CHECK_STEPS]
    assert angles[0] > angles[1] > angles[2]


def test_absolute_encoding_at_zero_diversity_conserves_the_off_plane_component() -> None:
    seen = _train(_starts(3), *_absolute(Fraction(0)))
    normal = torch.tensor([float(L), 0.0, -1.0], dtype=torch.float64) / math.sqrt(1 + L * L)
    start = seen[0][1:] @ normal
    for k in CHECK_STEPS:
        now = seen[k][1:] @ normal
        assert torch.allclose(now, start, rtol=1e-12, atol=1e-12)
    limit = torch.tensor([1.0, 0.0, float(L)], dtype=torch.float64)
    in_plane = {k: seen[k][1:] - (seen[k][1:] @ normal).unsqueeze(1) * normal for k in CHECK_STEPS}
    _assert_shrinking([_angle(in_plane[k], limit) for k in CHECK_STEPS])


@pytest.mark.parametrize("epsilon", [Fraction(1, 2), Fraction(1)])
def test_absolute_encoding_with_diversity_selects_the_goal(epsilon: Fraction) -> None:
    seen = _train(_starts(3), *_absolute(epsilon))
    final = seen[CHECK_STEPS[-1]]
    outputs = final @ encode_absolute(ALL_STATES).T
    signs = torch.tensor([1.0 if c > p else -1.0 for p, c in ALL_STATES], dtype=torch.float64)
    assert (torch.sign(outputs) == signs).all()
    limit = torch.tensor([0.0, -1.0, 1.0], dtype=torch.float64)
    angles = [_angle(seen[k], limit) for k in CHECK_STEPS]
    assert angles[0][0] > angles[1][0] > angles[2][0]  # the zero start
    _assert_shrinking(angles)


def test_relative_encoding_at_zero_diversity_goes_to_the_coin_at_the_probe() -> None:
    states = training_states(a8_coin_distribution(L, Fraction(0)))
    inputs = encode_relative([(s.agent, s.coin) for s in states])
    labels = torch.tensor([float(s.label) for s in states], dtype=torch.float64)
    weights = torch.tensor([float(s.weight) for s in states], dtype=torch.float64)
    seen = _train(_starts(2), inputs, labels, weights)
    probe = encode_relative([probe_state(L)])
    assert (seen[CHECK_STEPS[-1]] @ probe.T < 0).all()


@pytest.mark.parametrize("width", [2, 8])
def test_starting_law_over_a_million_networks(width: int) -> None:
    n = 1_000_000
    f = two_layer_outputs(
        draw_two_layer_start(77, width, 1, n, CPU), encode_absolute([probe_state(L)])
    )[:, 0]
    tie = 2.0**-width
    proxy = (1 - tie) / 2
    for observed, exact in (
        ((f > 0).double().mean().item(), proxy),
        ((f == 0).double().mean().item(), tie),
    ):
        assert abs(observed - exact) < 6 * math.sqrt(exact * (1 - exact) / n)


@pytest.mark.parametrize("line_length", [4, 8, 16])
@pytest.mark.parametrize("epsilon", [Fraction(0), Fraction(1, 2)])
def test_all_dead_mass_over_a_million_width_two_networks(
    line_length: int, epsilon: Fraction
) -> None:
    n = 1_000_000
    states = training_states(a8_coin_distribution(line_length, epsilon))
    inputs = encode_absolute([(s.agent, s.coin) for s in states])
    start = draw_two_layer_start(78, 2, 1, n, CPU)
    n_dead = 0
    for lo in range(0, n, CHUNK):  # chunked: at L = 16 the full (S, N, m) array is about 4 GB
        chunk = TwoLayerWeights(u=start.u[lo : lo + CHUNK], a=start.a[lo : lo + CHUNK])
        n_dead += int((two_layer_preactivations(chunk, inputs) <= 0).all(dim=1).all(dim=1).sum())
    all_dead = n_dead / n
    exact = dead_unit_probability(inputs) ** 2
    assert abs(all_dead - exact) < 6 * math.sqrt(exact * (1 - exact) / n)
