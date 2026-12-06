"""Layer 2: the stable logistic loss and its slope."""

import math

import pytest
import torch

from gm_lab.training.logistic_loss import logistic_loss, loss_gradient_factor, per_seed_loss


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_loss_is_exact_at_extreme_margins() -> None:
    loss = logistic_loss(_t(-1000, -37, 0, 37, 1000)).tolist()
    assert loss[0] == 1000.0 and loss[1] == 37.0
    assert loss[2] == pytest.approx(math.log(2), rel=1e-15)
    assert loss[3] == pytest.approx(8.533047625744066e-17, rel=1e-12)
    assert loss[4] == 0.0


def test_gradient_factor_at_margin_37_is_not_zero() -> None:
    factor = loss_gradient_factor(_t(37, 0, 800, 1000)).tolist()
    assert factor[0] == pytest.approx(-8.533047625744066e-17, rel=1e-12)
    assert factor[1] == -0.5
    assert factor[2] == 0.0 and factor[3] == 0.0


def test_gradient_factor_matches_autograd() -> None:
    z = _t(-5, -0.5, 0.3, 4).requires_grad_(True)
    logistic_loss(z).sum().backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, loss_gradient_factor(z.detach()), rtol=1e-14, atol=0)


def test_per_seed_loss_sums_over_states_and_never_averages_seeds() -> None:
    outputs = _t(1, -1, 0.5, 2).reshape(2, 2)
    labels = _t(1, -1)
    weights = _t(0.25, 0.75)
    loss = per_seed_loss(outputs, labels, weights)
    assert loss.shape == (2,)
    expected0 = 0.25 * math.log1p(math.exp(-1)) + 0.75 * math.log1p(math.exp(-1))
    expected1 = 0.25 * math.log1p(math.exp(-0.5)) + 0.75 * math.log1p(math.exp(2))
    assert loss.tolist() == pytest.approx([expected0, expected1], rel=1e-14)
    one = per_seed_loss(outputs[:1], labels, weights)
    assert one.item() == loss[0].item()
