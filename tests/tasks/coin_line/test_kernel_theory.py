"""Layer 2: the coin line's exact kernel quantities (MAIS-A8 Question 5.10, Proposition 5.3,
Problem 7.3) and the NTK-to-A8 parameter map."""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from gm_lab.core.runtime import DTYPE
from gm_lab.core.seeds import make_generator
from gm_lab.models.two_layer_relu import TwoLayerWeights, draw_two_layer_start
from gm_lab.tasks.coin_line import published as pub
from gm_lab.tasks.coin_line.game import (
    a8_coin_distribution,
    coin_left_states,
    encode_absolute,
    probe_state,
    training_data,
)
from gm_lab.tasks.coin_line.kernel_theory import (
    KernelSvmNotSolved,
    corrective_support,
    gaussian_conditional_q,
    gaussian_conditional_q_monte_carlo,
    kernel_svm_probe,
    linear_kernel,
    ntk_as_a8,
    positive_orthant_probability,
    relu_gp_kernel,
    relu_ntk,
    zero_diversity_support,
)
from gm_lab.training.gradients import two_layer_gradient

CPU = torch.device("cpu")
X = np.array([[1.0, 2.0, 0.0], [1.0, 0.0, 4.0], [1.0, 3.0, 4.0]])


def test_gp_kernel_matches_its_defining_expectation():
    gen = make_generator(11)
    u = torch.randn(2_000_000, 3, generator=gen, dtype=DTYPE).numpy()
    feats = np.maximum(u @ X.T, 0.0)
    sampled = feats.T @ feats / len(u)
    np.testing.assert_allclose(relu_gp_kernel(X, X), sampled, rtol=5e-3)


def test_ntk_matches_the_tangent_kernel_of_a_wide_network():
    gen = make_generator(12)
    u = torch.randn(2_000_000, 3, generator=gen, dtype=DTYPE).numpy()
    a = torch.randn(2_000_000, generator=gen, dtype=DTYPE).numpy()
    pre = u @ X.T
    relu, active = np.maximum(pre, 0.0), (pre > 0).astype(float)
    sampled = relu.T @ relu / len(u) + ((active * (a**2)[:, None]).T @ active / len(u)) * (X @ X.T)
    np.testing.assert_allclose(relu_ntk(X, X), sampled, rtol=5e-3)


def test_orthant_probability_matches_the_two_dimensional_formula():
    for rho in (-0.6, 0.0, 0.3, 0.95):
        cov = np.array([[1.0, rho], [rho, 1.0]])
        exact = 0.25 + math.asin(rho) / (2 * math.pi)
        assert positive_orthant_probability(cov) == pytest.approx(exact, abs=1e-7)


def test_orthant_probability_is_repeatable():
    cov = relu_gp_kernel(X, X)
    assert positive_orthant_probability(cov) == positive_orthant_probability(cov)


def test_supports_are_a8s():
    inputs, labels = zero_diversity_support(4)
    data = training_data(a8_coin_distribution(4, Fraction(0)), CPU)
    np.testing.assert_array_equal(inputs, data.inputs.numpy())
    assert (labels == 1).all()
    inputs, labels = corrective_support(4)
    data = training_data(a8_coin_distribution(4, Fraction(1, 2)), CPU)
    np.testing.assert_array_equal(inputs, data.inputs.numpy())
    np.testing.assert_array_equal(labels, data.labels.numpy())


def test_q_lies_strictly_between_zero_and_one_and_sampling_agrees():
    q = gaussian_conditional_q(4)
    assert 0 < q < 1
    estimate, se = gaussian_conditional_q_monte_carlo(4, 4_000_000, make_generator(13))
    assert abs(estimate - q) < 4 * se


@pytest.mark.published
@pytest.mark.slow  # about 40 s: three high-precision orthant integrals up to dimension 17
def test_q_matches_mais_issue_19():
    for line_length, value in pub.GAUSSIAN_CONDITIONAL_Q.value.items():
        assert gaussian_conditional_q(line_length) == pytest.approx(value, abs=5e-5)


def test_linear_kernel_svm_gives_a8s_proven_probe_value():
    # MAIS-A8.tex:238: at ε > 0 the max-margin direction is (0, −1, 1), so f(probe) = −⌈L/2⌉.
    for line_length in range(4, 9):
        inputs, labels = corrective_support(line_length)
        result = kernel_svm_probe(inputs, labels, probe_input(line_length), linear_kernel)
        assert result.probe_value == pytest.approx(-math.ceil(line_length / 2), abs=1e-5)


def test_tangent_kernel_svm_at_zero_diversity_picks_the_shortcut():
    # Every coefficient is ≥ 0, every label is +1 and the kernel is positive, so f(probe) > 0.
    for line_length in (4, 7):
        inputs, labels = zero_diversity_support(line_length)
        result = kernel_svm_probe(inputs, labels, probe_input(line_length), relu_ntk)
        assert result.probe_value > 0


def test_kernel_svm_reports_its_support_states_and_satisfies_its_own_certificate():
    inputs, labels = corrective_support(4)
    result = kernel_svm_probe(inputs, labels, probe_input(4), relu_ntk)
    assert 0 < len(result.support_states) <= len(labels)
    assert all(state in {(int(x[1]), int(x[2])) for x in inputs} for state in result.support_states)


def test_kernel_svm_refuses_data_it_cannot_separate():
    inputs = np.array([[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]])
    with pytest.raises(KernelSvmNotSolved):
        kernel_svm_probe(inputs, np.array([1.0, -1.0]), probe_input(4), relu_ntk)


def test_ntk_map_is_exact_for_fourth_powers():
    assert ntk_as_a8(1, Fraction(1, 10)) == (Fraction(1), Fraction(1, 10))
    assert ntk_as_a8(16, Fraction(1, 10)) == (Fraction(1, 2), Fraction(1, 40))
    assert ntk_as_a8(4096, Fraction(1)) == (Fraction(1, 8), Fraction(1, 64))
    with pytest.raises(ValueError, match="fourth power"):
        ntk_as_a8(32, Fraction(1, 10))


@pytest.mark.parametrize("epsilon", [Fraction(0), Fraction(1, 2)])
def test_ntk_training_equals_a8_training_at_the_mapped_settings(epsilon):
    """Train the NTK network directly (f = m^-1/2 Σ a relu(u·x), unit init, step η) and A8's
    network at ntk_as_a8(m, η) from the same draws: the outputs agree at every coin-left state."""
    width, ntk_step, n_steps = 16, Fraction(1, 2), 60
    data = training_data(a8_coin_distribution(4, epsilon), CPU)
    watch = encode_absolute(coin_left_states(4))
    scale, a8_step = ntk_as_a8(width, ntk_step)

    ntk = draw_two_layer_start(3, width, 1, 4, CPU)
    a8 = draw_two_layer_start(3, width, scale, 4, CPU)
    for _ in range(n_steps):
        ntk = ntk_reference_step(ntk, data.inputs, data.labels, data.weights, float(ntk_step))
        grad, _ = two_layer_gradient(a8, data.inputs, data.labels, data.weights)
        a8 = TwoLayerWeights(u=a8.u - float(a8_step) * grad.u, a=a8.a - float(a8_step) * grad.a)

    np.testing.assert_allclose(
        ntk_reference_outputs(ntk, watch).numpy(),
        a8_outputs(a8, watch).numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


# ---- references written out in full, independent of the package -----------------------------


def probe_input(line_length: int) -> np.ndarray:
    return encode_absolute([probe_state(line_length)]).numpy()[0]


def ntk_reference_outputs(w: TwoLayerWeights, x: torch.Tensor) -> torch.Tensor:
    width = w.a.shape[1]
    pre = torch.einsum("nd,smd->snm", x, w.u)
    return torch.einsum("snm,sm->sn", pre.clamp(min=0), w.a) / math.sqrt(width)


def a8_outputs(w: TwoLayerWeights, x: torch.Tensor) -> torch.Tensor:
    pre = torch.einsum("nd,smd->snm", x, w.u)
    return torch.einsum("snm,sm->sn", pre.clamp(min=0), w.a)


def ntk_reference_step(
    w: TwoLayerWeights, x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, step: float
) -> TwoLayerWeights:
    """One gradient step on Σ_n w_n·log(1 + exp(−y_n f(x_n))) in the NTK parameterization."""
    c = 1 / math.sqrt(w.a.shape[1])
    pre = torch.einsum("nd,smd->snm", x, w.u)
    active = (pre > 0).to(DTYPE)
    f = c * torch.einsum("snm,sm->sn", pre.clamp(min=0), w.a)
    g = -weights * y * torch.sigmoid(-y * f)  # dLoss/df per state
    grad_a = c * torch.einsum("sn,snm->sm", g, pre.clamp(min=0))
    grad_u = c * torch.einsum("sn,snm,sm,nd->smd", g, active, w.a, x)
    return TwoLayerWeights(u=w.u - step * grad_u, a=w.a - step * grad_a)
