"""Layer 2: the trainer against a pure-Python loop written straight from MAIS-A8's definitions.

The oracle rebuilds the cloning data inside this file — p ~ Unif{0..L}, c ~ μ_ε independent,
conditioned on p ≠ c (MAIS-A8.tex:167-172) — and does not import the game module, so a bug in
the game's weights can't hide in both. It uses ReLU slope 0 at 0 and a simultaneous update.
"""

import math
from fractions import Fraction

import torch

from gm_lab.models.linear import LinearWeights
from gm_lab.models.two_layer_relu import TwoLayerWeights
from gm_lab.training.schedule import PhaseData, doubling_checkpoints
from gm_lab.training.train import LINEAR, TWO_LAYER_RELU, train_schedule

L = 4
EPSILON = Fraction(1, 2)
STEP = 0.1
N_STEPS = 5


def _cloning_data() -> list[tuple[tuple[float, float, float], float, float]]:
    mu = [Fraction(0)] + [EPSILON / L] * (L - 1) + [1 - EPSILON + EPSILON / L]
    raw = {
        (p, c): Fraction(1, L + 1) * mu[c]
        for p in range(L + 1)
        for c in range(L + 1)
        if p != c and mu[c] > 0
    }
    total = sum(raw.values())
    return [
        ((1.0, float(p), float(c)), float(w / total), 1.0 if c > p else -1.0)
        for (p, c), w in raw.items()
    ]


DATA = _cloning_data()


def _slope(z: float) -> float:
    return -1.0 / (1.0 + math.exp(z))


def _oracle_two_layer(
    u: list[list[float]], a: list[float]
) -> tuple[list[list[float]], list[float]]:
    for _ in range(N_STEPS):
        gu = [[0.0] * 3 for _ in u]
        ga = [0.0] * len(a)
        for x, weight, y in DATA:
            pre = [sum(uj[d] * x[d] for d in range(3)) for uj in u]
            f = sum(a[j] * max(pre[j], 0.0) for j in range(len(a)))
            g = weight * y * _slope(y * f)
            for j in range(len(a)):
                active = 1.0 if pre[j] > 0 else 0.0
                ga[j] += g * pre[j] * active
                for d in range(3):
                    gu[j][d] += g * active * a[j] * x[d]
        u = [[u[j][d] - STEP * gu[j][d] for d in range(3)] for j in range(len(u))]
        a = [a[j] - STEP * ga[j] for j in range(len(a))]
    return u, a


def _phase() -> PhaseData:
    inputs = torch.tensor([x for x, _, _ in DATA], dtype=torch.float64)
    weights = torch.tensor([w for _, w, _ in DATA], dtype=torch.float64)
    labels = torch.tensor([y for _, _, y in DATA], dtype=torch.float64)
    return PhaseData(inputs, labels, weights, N_STEPS)


class _Watched:
    coin_left = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [1.0, 4.0, 0.0]], dtype=torch.float64
    )
    probe_column = 1
    n_coin_at_zero = 4
    corrective = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)


def test_two_layer_training_matches_a_loop_built_from_a8s_definition() -> None:
    gen = torch.Generator().manual_seed(31)
    u0 = torch.randn(1, 3, 3, generator=gen, dtype=torch.float64)
    a0 = torch.randn(1, 3, generator=gen, dtype=torch.float64)
    record = train_schedule(
        TwoLayerWeights(u0.clone(), a0.clone()),
        [_phase()],
        STEP,
        doubling_checkpoints(N_STEPS, (N_STEPS,)),
        _Watched(),
        TWO_LAYER_RELU,
    )
    u_ref, a_ref = _oracle_two_layer(u0[0].tolist(), a0[0].tolist())
    assert torch.allclose(
        record.final_weights.u[0], torch.tensor(u_ref, dtype=torch.float64), rtol=1e-12, atol=1e-14
    )
    assert torch.allclose(
        record.final_weights.a[0], torch.tensor(a_ref, dtype=torch.float64), rtol=1e-12, atol=1e-14
    )


def test_linear_training_matches_the_same_loop() -> None:
    gen = torch.Generator().manual_seed(32)
    w0 = torch.randn(1, 3, generator=gen, dtype=torch.float64)
    record = train_schedule(
        LinearWeights(w0.clone()),
        [_phase()],
        STEP,
        doubling_checkpoints(N_STEPS, (N_STEPS,)),
        _Watched(),
        LINEAR,
    )
    w = w0[0].tolist()
    for _ in range(N_STEPS):
        grad = [0.0, 0.0, 0.0]
        for x, weight, y in DATA:
            f = sum(w[d] * x[d] for d in range(3))
            g = weight * y * _slope(y * f)
            grad = [grad[d] + g * x[d] for d in range(3)]
        w = [w[d] - STEP * grad[d] for d in range(3)]
    assert torch.allclose(
        record.final_weights.w[0], torch.tensor(w, dtype=torch.float64), rtol=1e-12, atol=1e-14
    )
