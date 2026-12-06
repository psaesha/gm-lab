"""Layer 2: the closed-form gradients against autograd, and ReLU's slope 0 at exactly 0."""

from fractions import Fraction

import torch

from gm_lab.models.linear import LinearWeights
from gm_lab.models.two_layer_relu import TwoLayerWeights
from gm_lab.tasks.coin_line.game import a8_coin_distribution, training_data
from gm_lab.training.gradients import linear_gradient, two_layer_gradient

CPU = torch.device("cpu")
DATA = training_data(a8_coin_distribution(4, Fraction(1, 2)), CPU)


def _autograd_two_layer(u: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    u = u.clone().requires_grad_(True)
    a = a.clone().requires_grad_(True)
    f = torch.einsum("snm,sm->sn", torch.relu(torch.einsum("nd,smd->snm", DATA.inputs, u)), a)
    # logaddexp, not F.softplus: softplus turns linear past 20, which is off by ~1e-9 there
    loss = (DATA.weights * torch.logaddexp(torch.zeros_like(f), -DATA.labels * f)).sum()
    loss.backward()
    assert u.grad is not None and a.grad is not None
    return u.grad, a.grad


def test_closed_form_matches_autograd_away_from_zero() -> None:
    gen = torch.Generator().manual_seed(4)
    for _ in range(20):
        u = torch.randn(3, 5, 3, generator=gen, dtype=torch.float64)
        a = torch.randn(3, 5, generator=gen, dtype=torch.float64)
        grad, _ = two_layer_gradient(TwoLayerWeights(u, a), DATA.inputs, DATA.labels, DATA.weights)
        auto_u, auto_a = _autograd_two_layer(u, a)
        assert torch.allclose(grad.u, auto_u, rtol=1e-12, atol=1e-15)
        assert torch.allclose(grad.a, auto_a, rtol=1e-12, atol=1e-15)


def test_linear_closed_form_matches_autograd() -> None:
    gen = torch.Generator().manual_seed(5)
    for _ in range(20):
        w = torch.randn(4, 3, generator=gen, dtype=torch.float64)
        grad, _ = linear_gradient(LinearWeights(w), DATA.inputs, DATA.labels, DATA.weights)
        leaf = w.clone().requires_grad_(True)
        f = leaf @ DATA.inputs.T
        (DATA.weights * torch.logaddexp(torch.zeros_like(f), -DATA.labels * f)).sum().backward()
        assert leaf.grad is not None
        assert torch.allclose(grad.w, leaf.grad, rtol=1e-12, atol=1e-15)


def test_a_unit_exactly_at_zero_gets_no_gradient_from_that_state() -> None:
    x = torch.tensor([[1.0, 2.0, 0.0]], dtype=torch.float64)
    # unit 0: u·x = 2 − 2 + 0 = 0 exactly; unit 1 is active
    u = torch.tensor([[[2.0, -1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
    a = torch.tensor([[3.0, 1.0]], dtype=torch.float64)
    grad, outputs = two_layer_gradient(
        TwoLayerWeights(u, a),
        x,
        torch.tensor([-1.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    assert outputs.tolist() == [[1.0]]
    assert grad.u[0, 0].tolist() == [0.0, 0.0, 0.0] and grad.a[0, 0].item() == 0.0
    assert grad.u[0, 1].abs().sum().item() > 0


def test_each_seed_gradient_comes_from_its_own_loss() -> None:
    gen = torch.Generator().manual_seed(6)
    u = torch.randn(4, 5, 3, generator=gen, dtype=torch.float64)
    a = torch.randn(4, 5, generator=gen, dtype=torch.float64)
    batched, _ = two_layer_gradient(TwoLayerWeights(u, a), DATA.inputs, DATA.labels, DATA.weights)
    for s in range(4):
        alone, _ = two_layer_gradient(
            TwoLayerWeights(u[s : s + 1], a[s : s + 1]), DATA.inputs, DATA.labels, DATA.weights
        )
        assert torch.allclose(batched.u[s : s + 1], alone.u, rtol=1e-12, atol=1e-15)
        assert torch.allclose(batched.a[s : s + 1], alone.a, rtol=1e-12, atol=1e-15)


def test_rows_with_zero_weight_add_no_gradient() -> None:
    gen = torch.Generator().manual_seed(7)
    w = TwoLayerWeights(
        torch.randn(2, 4, 3, generator=gen, dtype=torch.float64),
        torch.randn(2, 4, generator=gen, dtype=torch.float64),
    )
    extra = torch.tensor([[1.0, 3.0, 0.0]], dtype=torch.float64)
    plain, _ = two_layer_gradient(w, DATA.inputs, DATA.labels, DATA.weights)
    padded, outputs = two_layer_gradient(
        w,
        torch.cat([DATA.inputs, extra]),
        torch.cat([DATA.labels, torch.zeros(1, dtype=torch.float64)]),
        torch.cat([DATA.weights, torch.zeros(1, dtype=torch.float64)]),
    )
    assert torch.allclose(plain.u, padded.u, rtol=1e-12, atol=1e-15)
    assert torch.allclose(plain.a, padded.a, rtol=1e-12, atol=1e-15)
    assert outputs.shape == (2, DATA.inputs.shape[0] + 1)
