"""Layer 2: A8's two-layer ReLU network, batched over seeds, and its seeded starts."""

import math
from fractions import Fraction

import torch

from gm_lab.models.two_layer_relu import (
    TwoLayerWeights,
    count_parameters,
    draw_two_layer_start,
    two_layer_outputs,
    two_layer_preactivations,
)
from gm_lab.tasks.coin_line.game import encode_absolute, probe_state

CPU = torch.device("cpu")
PROBE_4 = encode_absolute([probe_state(4)])


def test_four_parameters_per_unit() -> None:
    w = draw_two_layer_start(1, 8, 1, 3, CPU)
    assert count_parameters(8) == 32
    assert (w.u[0].numel() + w.a[0].numel()) == count_parameters(8)
    assert w.u.shape == (3, 8, 3) and w.a.shape == (3, 8)


def test_doubling_every_weight_multiplies_every_output_by_four() -> None:
    w = draw_two_layer_start(1, 8, 1, 5, CPU)
    x = encode_absolute([(p, c) for p in range(5) for c in range(5)])
    doubled = TwoLayerWeights(u=2 * w.u, a=2 * w.a)
    assert torch.equal(two_layer_outputs(doubled, x), 4 * two_layer_outputs(w, x))


def test_start_at_scale_two_is_exactly_twice_the_start_at_scale_one() -> None:
    one = draw_two_layer_start(3, 8, 1, 4, CPU)
    two = draw_two_layer_start(3, 8, 2, 4, CPU)
    assert torch.equal(two.u, 2 * one.u) and torch.equal(two.a, 2 * one.a)


def test_exact_fraction_scale_is_used() -> None:
    a = draw_two_layer_start(3, 8, Fraction(3, 10), 2, CPU)
    b = draw_two_layer_start(3, 8, 1, 2, CPU)
    assert torch.equal(a.u, b.u * 0.3)


def test_start_at_scale_one_has_unit_spread() -> None:
    w = draw_two_layer_start(11, 30, 1, 2500, CPU)
    values = torch.cat([w.u.flatten(), w.a.flatten()])
    assert values.numel() == 300_000
    assert abs(values.var().item() - 1) < 0.01
    assert abs(values.mean().item()) < 0.01


def test_seed_seven_starts_identically_in_16_and_64_seed_draws() -> None:
    small = draw_two_layer_start(5, 8, 1, 16, CPU)
    large = draw_two_layer_start(5, 8, 1, 64, CPU)
    assert torch.equal(small.u, large.u[:16]) and torch.equal(small.a[7], large.a[7])


def test_paired_cells_share_standard_draws_and_unpaired_cells_do_not() -> None:
    paired_a = draw_two_layer_start(5, 8, Fraction(1, 10), 4, CPU)
    paired_b = draw_two_layer_start(5, 8, 1, 4, CPU)
    assert torch.equal(paired_a.u, paired_b.u * 0.1)
    one = draw_two_layer_start(5, 8, 1, 4, CPU, cell_label=("cell=aaaa",))
    other = draw_two_layer_start(5, 8, 1, 4, CPU, cell_label=("cell=bbbb",))
    assert not torch.equal(one.u, other.u)
    assert not torch.equal(one.u, paired_b.u)


def test_unpaired_cells_draw_different_starts() -> None:
    one = draw_two_layer_start(5, 2, 1, 64, CPU, cell_label=("cell=1",))
    other = draw_two_layer_start(5, 2, 1, 64, CPU, cell_label=("cell=2",))
    assert (one.a != other.a).all()


def test_widths_draw_independently() -> None:
    narrow = draw_two_layer_start(5, 2, 1, 4, CPU)
    wide = draw_two_layer_start(5, 8, 1, 4, CPU)
    assert not torch.equal(narrow.u, wide.u[:, :2])


def _init_law_check(width: int, n_seeds: int) -> None:
    w = draw_two_layer_start(17, width, 1, n_seeds, CPU)
    f = two_layer_outputs(w, PROBE_4)[:, 0]
    exact_tie = 2.0**-width
    exact_proxy = (1 - exact_tie) / 2
    for observed, exact in (
        ((f > 0).double().mean().item(), exact_proxy),
        ((f == 0).double().mean().item(), exact_tie),
    ):
        se = math.sqrt(exact * (1 - exact) / n_seeds)
        assert abs(observed - exact) < 5 * se


def test_init_law_matches_the_exact_law_at_width_two() -> None:
    _init_law_check(2, 200_000)


def test_init_law_matches_the_exact_law_at_width_eight() -> None:
    _init_law_check(8, 200_000)


def test_an_exact_zero_at_the_probe_needs_every_unit_inactive() -> None:
    w = draw_two_layer_start(23, 2, 1, 20_000, CPU)
    f = two_layer_outputs(w, PROBE_4)[:, 0]
    inactive = (two_layer_preactivations(w, PROBE_4)[:, 0, :] <= 0).all(dim=1)
    assert torch.equal(f == 0, inactive)


def test_batched_outputs_equal_one_at_a_time_outputs() -> None:
    w = draw_two_layer_start(1, 8, 1, 6, CPU)
    x = encode_absolute([(p, c) for p in range(5) for c in range(5)])
    batched = two_layer_outputs(w, x)
    for s in range(6):
        alone = two_layer_outputs(TwoLayerWeights(u=w.u[s : s + 1], a=w.a[s : s + 1]), x)
        assert torch.allclose(batched[s : s + 1], alone, rtol=1e-13, atol=1e-15)


def test_outputs_are_float64() -> None:
    w = draw_two_layer_start(1, 8, 1, 2, CPU)
    assert two_layer_outputs(w, PROBE_4).dtype == torch.float64
