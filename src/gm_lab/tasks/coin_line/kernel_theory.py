"""
Exact kernel quantities of the coin line, and the NTK parameterization in A8's terms
-----------------------------------------------------------------------------------
Infinite-width objects from MAIS-A8 that need no training, computed from A8's own definitions
and the game's own supports. NumPy and SciPy, float64 throughout.

Kernels (rows of x and y are inputs (1, p, c)):
- relu_gp_kernel(x, y): K(x, y) = E_{u~N(0,I)}[relu(u·x)·relu(u·y)]
  = ‖x‖‖y‖/(2π)·(sin θ + (π − θ)·cos θ), θ the angle between x and y (Cho and Saul). The
  Gaussian-process prior of A8 Question 5.10 (MAIS-A8.tex:393).
- relu_ntk(x, y): the two-layer ReLU tangent kernel of A8 Proposition 5.3 (MAIS-A8.tex:288-293),
  NTK parameterization, both layers trained: K(x, y) + (x·y)·(π − θ)/(2π).
- linear_kernel(x, y): x·y, the linear model (used to check the SVM against A8's theorem).

Supports, from game.py: zero_diversity_support(L) is A8's S_0 (every label +1);
corrective_support(L) is S_+ with labels sign(c − p), the support at every ε > 0.

The Gaussian conditional probability of A8 Question 5.10 (MAIS-O86; requested by MAIS-O91):
- positive_orthant_probability(cov): P(g > 0 in every coordinate), g ~ N(0, cov), by Genz's
  numerical integration (SciPy, fixed seed, so a rerun gives the same number).
- gaussian_conditional_q(L) = P(g(probe) > 0 | g > 0 on S_0) for g ~ GP(0, relu_gp_kernel): a
  ratio of two orthant probabilities.
- gaussian_conditional_q_monte_carlo(L, n_draws, generator): the same by direct sampling, an
  independent check; returns (estimate, standard error).

The kernel support-vector machine of A8 Problem 7.3 (MAIS-O90, last sentence):
- kernel_svm_probe(inputs, labels, probe, kernel): the hard-margin SVM with no bias term (the
  input already carries a constant 1) and its output at the probe. The hard margin depends only
  on which states appear, not on their weights, so on S_+ it is one answer for every ε > 0.
  Solved on the dual by L-BFGS-B; on a full-rank Gram matrix the answer is then made exact by an
  active-set solve and checked against the optimality (KKT) conditions to 1e-7. On a
  rank-deficient Gram (the linear kernel) the coefficients are not unique, the solver's answer
  is used as it is and checked to 1e-6. A failed check, or data that cannot be separated, raises
  KernelSvmNotSolved.

The NTK parameterization in A8's terms (MAIS-O90, MAIS #28):
- ntk_as_a8(width, ntk_step) -> (init_scale, step_size). Gradient descent at step η on
  f = m^(-1/2)·Σ a_j relu(u_j·x) with a_j, u_j ~ N(0, 1) is exactly gradient descent at step
  η/√m on A8's f = Σ b_j relu(v_j·x) started from b = m^(-1/4)·a, v = m^(-1/4)·u: the two
  networks give the same output at every input after every step. (b_j relu(v_j·x) equals
  m^(-1/2)·a_j relu(u_j·x) because ReLU is positively homogeneous; each gradient picks up a factor
  m^(-1/4) from the chain rule; v·x and u·x share their sign, so ReLU's zero-slope convention
  is the same.) With A8's scaled draws this is init scale m^(-1/4) and step η/√m. The width must
  be a fourth power (1, 16, 81, 256, ...) so both stay exact fractions.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

from gm_lab.core.runtime import DTYPE
from gm_lab.tasks.coin_line.game import (
    State,
    a8_coin_distribution,
    encode_absolute,
    probe_state,
    training_data,
)

type Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]

GENZ_MAX_POINTS = 10_000_000
GENZ_TOLERANCE = 1e-9
GENZ_SEED = 20261210
KKT_TOLERANCE = 1e-7  # after the exact active-set solve (full-rank Gram)
SOLVER_KKT_TOLERANCE = (
    1e-6  # the solver's answer alone (rank-deficient Gram, e.g. the linear kernel)
)
_CPU = torch.device("cpu")


class KernelSvmNotSolved(RuntimeError):
    """The hard-margin kernel SVM has no solution here, or the solver's answer failed its check."""


@dataclass(frozen=True)
class KernelSvmResult:
    """The SVM's output at the probe, and the training states it rests on (its support vectors)."""

    probe_value: float
    support_states: tuple[State, ...]


def _norms_and_angles(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
    return norms, np.arccos(np.clip((x @ y.T) / norms, -1.0, 1.0))


def relu_gp_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """E[relu(u·x)·relu(u·y)] over u ~ N(0, I), for every row pair: (N, M)."""
    norms, theta = _norms_and_angles(x, y)
    return norms / (2 * math.pi) * (np.sin(theta) + (math.pi - theta) * np.cos(theta))


def relu_ntk(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The two-layer ReLU tangent kernel (both layers trained), for every row pair: (N, M)."""
    _, theta = _norms_and_angles(x, y)
    return relu_gp_kernel(x, y) + (x @ y.T) * (math.pi - theta) / (2 * math.pi)


def linear_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x·y for every row pair: (N, M)."""
    return x @ y.T


def zero_diversity_support(line_length: int) -> tuple[np.ndarray, np.ndarray]:
    """A8's S_0 as inputs (L, 3) and labels (L), every label +1."""
    data = training_data(a8_coin_distribution(line_length, Fraction(0)), _CPU)
    return data.inputs.numpy(), data.labels.numpy()


def corrective_support(line_length: int) -> tuple[np.ndarray, np.ndarray]:
    """A8's S_+ (the support at every ε > 0) as inputs (L², 3) and labels sign(c − p)."""
    data = training_data(a8_coin_distribution(line_length, Fraction(1, 2)), _CPU)
    return data.inputs.numpy(), data.labels.numpy()


def _probe_input(line_length: int) -> np.ndarray:
    return encode_absolute([probe_state(line_length)]).numpy()


def positive_orthant_probability(cov: np.ndarray) -> float:
    """P(every coordinate of g > 0) for g ~ N(0, cov), by Genz's method with a fixed seed."""
    zeros = np.zeros(len(cov))
    law = multivariate_normal(
        mean=zeros,
        cov=cov,  # pyright: ignore[reportArgumentType]  (SciPy's signature infers int from its default)
        allow_singular=True,
        seed=GENZ_SEED,
        maxpts=GENZ_MAX_POINTS,
        abseps=GENZ_TOLERANCE,
        releps=GENZ_TOLERANCE,
    )
    return float(law.cdf(zeros))  # P(g ≤ 0) equals P(g ≥ 0) by symmetry


def _q_covariance(line_length: int) -> np.ndarray:
    """The GP covariance on S_0 followed by the probe: (L + 1, L + 1)."""
    inputs, _ = zero_diversity_support(line_length)
    x = np.vstack([inputs, _probe_input(line_length)])
    return relu_gp_kernel(x, x)


def gaussian_conditional_q(line_length: int) -> float:
    """Q(L) = P(g(probe) > 0 | g > 0 on every S_0 input), by two orthant integrals."""
    cov = _q_covariance(line_length)
    return positive_orthant_probability(cov) / positive_orthant_probability(cov[:-1, :-1])


def gaussian_conditional_q_monte_carlo(
    line_length: int, n_draws: int, generator: torch.Generator, chunk: int = 1_000_000
) -> tuple[float, float]:
    """Q(L) by sampling the Gaussian vector directly: (estimate, its standard error)."""
    cov = torch.tensor(_q_covariance(line_length), dtype=DTYPE)
    values, vectors = torch.linalg.eigh(cov)
    root = vectors * values.clamp(min=0).sqrt()
    conditioned = both = 0
    for start in range(0, n_draws, chunk):
        size = min(chunk, n_draws - start)
        g = torch.randn(size, len(cov), generator=generator, dtype=DTYPE) @ root.T
        train_positive = (g[:, :-1] > 0).all(dim=1)
        conditioned += int(train_positive.sum())
        both += int((train_positive & (g[:, -1] > 0)).sum())
    estimate = both / conditioned
    return estimate, math.sqrt(estimate * (1 - estimate) / conditioned)


def _kkt_holds(gram: np.ndarray, alpha: np.ndarray, tolerance: float) -> bool:
    """α ≥ 0, every margin ≥ 1, and margin = 1 wherever α > 0, all within tolerance."""
    margins = gram @ alpha
    on = alpha > tolerance * max(1.0, float(alpha.max()))
    return bool(
        alpha.min() >= -tolerance
        and margins.min() >= 1 - tolerance
        and np.all(np.abs(margins[on] - 1) <= tolerance)
    )


def _active_set_solve(gram: np.ndarray, start: np.ndarray) -> np.ndarray | None:
    """Exact dual solution from a near-optimal start, by adding and dropping support vectors."""
    active = set(np.flatnonzero(start > 1e-7 * start.max()).tolist())
    for _ in range(4 * len(gram)):
        support = sorted(active)
        alpha = np.zeros(len(gram))
        alpha[support] = np.linalg.solve(gram[np.ix_(support, support)], np.ones(len(support)))
        if alpha[support].min() < 0:
            active.discard(support[int(np.argmin(alpha[support]))])
        elif (gram @ alpha).min() < 1 - 1e-12:
            active.add(int(np.argmin(gram @ alpha)))
        else:
            return alpha
    return None


def kernel_svm_probe(
    inputs: np.ndarray, labels: np.ndarray, probe: np.ndarray, kernel: Kernel
) -> KernelSvmResult:
    """The hard-margin kernel SVM (no bias) on these labelled inputs, read at the probe."""
    gram = (labels[:, None] * labels[None, :]) * kernel(inputs, inputs)
    n = len(labels)
    solved = minimize(
        lambda a: 0.5 * a @ gram @ a - a.sum(),
        np.full(n, 0.1),
        jac=lambda a: gram @ a - 1.0,
        bounds=[(0.0, None)] * n,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 100_000},
    )
    alpha, tolerance = solved.x, SOLVER_KKT_TOLERANCE
    if np.linalg.matrix_rank(gram) == n and np.isfinite(alpha).all() and alpha.max() > 0:
        exact = _active_set_solve(gram, alpha)
        if exact is not None:
            alpha, tolerance = exact, KKT_TOLERANCE
    if not np.isfinite(alpha).all() or not _kkt_holds(gram, alpha, tolerance):
        raise KernelSvmNotSolved("no hard-margin solution met the optimality conditions")
    on = alpha > tolerance * max(1.0, float(alpha.max()))
    value = float((alpha * labels) @ kernel(inputs, probe[None, :])[:, 0])
    states = tuple((int(x[1]), int(x[2])) for x in inputs[on])
    return KernelSvmResult(probe_value=value, support_states=states)


def ntk_as_a8(width: int, ntk_step: Fraction) -> tuple[Fraction, Fraction]:
    """A8's (init scale, step size) that reproduce NTK-parameterized training exactly."""
    root = round(width**0.25)
    if width < 1 or root**4 != width:
        raise ValueError(f"width {width} is not a fourth power (1, 16, 81, 256, ...)")
    return Fraction(1, root), Fraction(ntk_step) / root**2
