"""Layer 2: saturation, weight norms, largest logits and per-unit contributions."""

import math

import torch

from gm_lab.models.two_layer_relu import TwoLayerWeights
from gm_lab.readouts.diagnostics import (
    count_saturated_states,
    largest_abs_logit,
    unit_contributions,
    weight_norms,
)


def test_saturated_states_counted_where_the_factor_is_exactly_zero() -> None:
    margins = torch.tensor(
        [[37.0, 800.0, 1000.0, -5.0], [900.0, 900.0, 0.0, 1.0]], dtype=torch.float64
    )
    weights = torch.tensor([0.25, 0.25, 0.0, 0.5], dtype=torch.float64)
    assert count_saturated_states(margins, weights).tolist() == [1, 2]


def test_weight_norms_equal_hand_values() -> None:
    w = TwoLayerWeights(
        u=torch.tensor([[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]], dtype=torch.float64),
        a=torch.tensor([[1.0, -2.0]], dtype=torch.float64),
    )
    norms = weight_norms(w)[0].tolist()
    assert norms[0] == 5.0 and norms[1] == math.sqrt(5)


def test_largest_abs_logit() -> None:
    outputs = torch.tensor([[1.0, -7.0, 3.0], [0.0, 0.0, 0.5]], dtype=torch.float64)
    assert largest_abs_logit(outputs).tolist() == [7.0, 0.5]


def test_unit_contributions() -> None:
    w = TwoLayerWeights(
        u=torch.tensor([[[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]], dtype=torch.float64),
        a=torch.tensor([[2.0, 5.0]], dtype=torch.float64),
    )
    x = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
    assert unit_contributions(w, x).tolist() == [[6.0, 0.0]]
