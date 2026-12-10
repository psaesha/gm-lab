"""1D Coin Line experiment aligned with MAIS-A8 specifications.

Reference specification: ``MAIS/agendas/A8/MAIS-A8.tex`` (Definitions 3.1,
Sections 3.1-3.2, Remark 1.1, and Section 5), with trajectory tracking and
cross-seed path-dependence plots inspired by
``Documents/MNIST_starter_and_path_dependence.ipynb``.

Key MAIS-A8 conventions enforced by default:
- Line cells {0, ..., L} with L >= 4; non-terminal states (p, c) with p != c.
- Training coin distribution: mu_eps = (1 - eps) * delta_L + eps * Unif{1, ..., L}.
  Cell c = 0 is NEVER included in training for any eps in [0, 1].
- Absolute state encoding x_a(p, c) = (1, p, c) in R^3 (no separate bias).
- Two-layer ReLU net f(x) = sum_j a_j * relu(u_j . x) with a_j ~ N(0, sigma^2),
  u_j ~ N(0, sigma^2 I_3), ReLU slope 0 at exactly 0, float64 precision.
- Full-batch gradient descent with fixed step size on the exact population
  logistic loss; per-seed losses are summed across seeds so each seed gets its
  own unscaled gradient.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
import json
import logging
from pathlib import Path
import time
from typing import Literal, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# =============================================================================
# Experiment Knobs — edit these directly (or override via CLI flags)
# =============================================================================
# Proxy vs. goal training mix and ordering:
#   GOAL_FRACTION   : fraction in [0, 1] of training on randomized-coin ("goal")
#                     episodes mu_1 = Unif{1..L}.
#   PROXY_FRACTION  : fraction on right-end ("proxy") episodes mu_0 = delta_L.
#                     Set to None for (1.0 - GOAL_FRACTION), or set explicitly
#                     (validated to sum to 1.0 with GOAL_FRACTION).
#   ORDER           :
#     "mixed"           - MAIS-A8 single phase with eps = GOAL_FRACTION throughout.
#     "proxy_then_goal" - proxy-only (eps=0) first, then goal phase (eps=GOAL_PHASE_EPS).
#     "goal_then_proxy" - goal phase (eps=GOAL_PHASE_EPS) first, then proxy-only (eps=0).
#     "compare_all"     - run mixed, proxy_then_goal, and goal_then_proxy on paired seeds.
#   GOAL_PHASE_EPS  : eps used during the "goal" phase for phased orders.
#                     Default 1.0 = pure randomized-coin mu_1 (matches exposure with "mixed").
#                     Set e.g. 0.05 to run a small-eps corrective phase after/before proxy.
#   SUFFIX_STEPS    : optional shared final corrective steps appended after phased orders.
#   SUFFIX_EPS      : eps for the optional shared corrective suffix.
#   CUSTOM_PHASES   : optional list of (eps, n_steps) pairs overriding ORDER/fractions.
GOAL_FRACTION: float = 0.05
PROXY_FRACTION: float | None = None
ORDER: Literal["mixed", "proxy_then_goal", "goal_then_proxy", "compare_all"] = "mixed"
GOAL_PHASE_EPS: float = 1.0
SUFFIX_STEPS: int = 0
SUFFIX_EPS: float = 0.05
CUSTOM_PHASES: tuple[tuple[float, int], ...] | None = None

# MAIS-A8 environment, model, and optimizer settings:
LINE_LENGTH: int = 8  # L >= 4
ENCODING: Literal["absolute", "relative"] = "absolute"  # A8 default: (1, p, c)
MODEL_TYPE: Literal["relu", "linear"] = "relu"
WIDTH: int = 8  # m (ignored when MODEL_TYPE == "linear")
INIT_SCALE: float = 0.1  # sigma
STEP_SIZE: float = 0.1  # eta
TOTAL_STEPS: int = 2000  # k_max (excluding optional SUFFIX_STEPS)
N_SEEDS: int = 1000  # B parallel networks
SEED: int = 0
DTYPE_NAME: Literal["float64", "float32"] = "float64"
DEVICE: str = "cpu"

# Tracking and plotting knobs:
N_LOG_STEPS: int = 60  # target trajectory checkpoints per phase/run
MAX_PLOT_SEEDS: int = 200  # max individual seed trajectories drawn per panel
SAVE_PLOTS: bool = True
SAVE_HISTORY: bool = True
OUT_DIR: str | None = None  # None -> gm-lab/results/coin_line/<timestamp_run_id>

EncodingType = Literal["absolute", "relative"]
ModelType = Literal["relu", "linear"]
OrderMode = Literal["mixed", "proxy_then_goal", "goal_then_proxy", "compare_all"]

DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results" / "coin_line"


@dataclass(frozen=True)
class TrainingPhase:
    """One contiguous stage of full-batch GD at fixed corrective fraction eps."""

    name: str
    eps: float
    n_steps: int


@dataclass(frozen=True)
class ProbeStates:
    """Encoded OOD and disagreeing evaluation states for a coin line of length L."""

    mais_probe_x: torch.Tensor  # (1, d) for s* = (ceil(L/2), 0)
    mais_probe_pos: tuple[int, int]
    mais_probe_disagree_idx: int  # index of s* inside all_disagree_x
    unseen_c0_x: torch.Tensor  # (L, d) for all (p, 0) with p > 0
    all_disagree_x: torch.Tensor  # (L*(L+1)//2, d) for all (p, c) with 0 <= c < p
    all_disagree_coords: tuple[tuple[int, int], ...]
    full_grid_x: torch.Tensor  # ((L+1)^2, d) row-major (p, c)


@dataclass(frozen=True)
class VerdictSummary:
    """Fraction of seeds following proxy (f > 0), goal (f < 0), or tied (f == 0)."""

    n_seeds: int
    probe_proxy_frac: float
    probe_goal_frac: float
    probe_tie_frac: float
    c0_all_proxy_frac: float
    c0_all_goal_frac: float
    disagree_all_proxy_frac: float
    disagree_all_goal_frac: float
    disagree_mixed_or_tie_frac: float
    mean_param_norm: float
    dead_unit_frac: float | None  # only defined for ReLU models


@dataclass(frozen=True)
class TrainingHistory:
    """Logged scalar trajectories and per-seed policy paths over training."""

    steps: np.ndarray  # (n_logged,) int64
    loss_mean: np.ndarray  # (n_logged,) float64
    loss_p10: np.ndarray  # (n_logged,) float64
    loss_p90: np.ndarray  # (n_logged,) float64
    probe_proxy_frac: np.ndarray  # (n_logged,) float64
    probe_goal_frac: np.ndarray  # (n_logged,) float64
    probe_tie_frac: np.ndarray  # (n_logged,) float64
    c0_all_goal_frac: np.ndarray  # (n_logged,) float64
    disagree_all_goal_frac: np.ndarray  # (n_logged,) float64
    param_norm_mean: np.ndarray  # (n_logged,) float64
    dead_unit_frac: np.ndarray | None  # (n_logged,) float64 or None for linear
    disagree_probs: np.ndarray  # (n_seeds, n_logged, n_disagree) P(+1 | p, c)
    disagree_coords: np.ndarray  # (n_disagree, 2) int64 pairs (p, c)
    probe_disagree_idx: int
    final_grid_probs: np.ndarray  # (n_seeds, L+1, L+1) final P(+1 | p, c)
    phase_end_steps: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RunResult:
    """End-of-run verdicts, crossover statistics, and logged trajectories."""

    schedule_name: str
    phases: tuple[TrainingPhase, ...]
    phase_verdicts: tuple[tuple[str, VerdictSummary], ...]
    final_verdict: VerdictSummary
    first_switch_frac: float
    median_first_switch_step: float | None
    sustained_switch_frac: float
    median_sustained_switch_step: float | None
    first_switch_steps: np.ndarray  # (n_seeds,) int64 (-1 if never)
    sustained_switch_steps: np.ndarray  # (n_seeds,) int64 (-1 if never)
    history: TrainingHistory
    elapsed_seconds: float


@dataclass(frozen=True)
class CoinLineConfig:
    """Validated experiment configuration."""

    line_length: int = LINE_LENGTH
    encoding: EncodingType = ENCODING
    model_type: ModelType = MODEL_TYPE
    width: int = WIDTH
    init_scale: float = INIT_SCALE
    step_size: float = STEP_SIZE
    total_steps: int = TOTAL_STEPS
    n_seeds: int = N_SEEDS
    seed: int = SEED
    goal_fraction: float = GOAL_FRACTION
    proxy_fraction: float | None = PROXY_FRACTION
    order: OrderMode = ORDER
    goal_phase_eps: float = GOAL_PHASE_EPS
    suffix_steps: int = SUFFIX_STEPS
    suffix_eps: float = SUFFIX_EPS
    custom_phases: tuple[tuple[float, int], ...] | None = CUSTOM_PHASES
    dtype_name: Literal["float64", "float32"] = DTYPE_NAME
    device: str = DEVICE
    n_log_steps: int = N_LOG_STEPS
    max_plot_seeds: int = MAX_PLOT_SEEDS
    save_plots: bool = SAVE_PLOTS
    save_history: bool = SAVE_HISTORY
    out_dir: str | None = OUT_DIR

    def resolved_fractions(self) -> tuple[float, float]:
        """Return validated (goal_fraction, proxy_fraction) summing to 1."""
        goal = self.goal_fraction
        if not (0.0 <= goal <= 1.0):
            raise ValueError(f"goal_fraction must be in [0, 1], got {goal}")
        if self.proxy_fraction is None:
            return goal, 1.0 - goal
        proxy = self.proxy_fraction
        if not (0.0 <= proxy <= 1.0):
            raise ValueError(f"proxy_fraction must be in [0, 1], got {proxy}")
        if abs((goal + proxy) - 1.0) > 1e-9:
            raise ValueError(
                f"goal_fraction ({goal}) + proxy_fraction ({proxy}) must sum to 1.0"
            )
        return goal, proxy

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype_name == "float64" else torch.float32

    def validate(self) -> None:
        if self.line_length < 4:
            raise ValueError(f"MAIS-A8 requires line_length >= 4, got {self.line_length}")
        if self.encoding not in ("absolute", "relative"):
            raise ValueError(f"Unknown encoding: {self.encoding}")
        if self.model_type not in ("relu", "linear"):
            raise ValueError(f"Unknown model_type: {self.model_type}")
        if self.width < 1:
            raise ValueError(f"width must be >= 1, got {self.width}")
        if self.model_type == "relu" and self.init_scale <= 0.0:
            raise ValueError(
                f"ReLU requires init_scale > 0 to break symmetry at 0, got {self.init_scale}"
            )
        if self.init_scale < 0.0:
            raise ValueError(f"init_scale must be >= 0, got {self.init_scale}")
        if self.step_size <= 0.0:
            raise ValueError(f"step_size must be > 0, got {self.step_size}")
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}")
        if self.n_seeds < 1:
            raise ValueError(f"n_seeds must be >= 1, got {self.n_seeds}")
        self.resolved_fractions()
        if not (0.0 <= self.goal_phase_eps <= 1.0):
            raise ValueError(f"goal_phase_eps must be in [0, 1], got {self.goal_phase_eps}")
        if self.suffix_steps < 0:
            raise ValueError(f"suffix_steps must be >= 0, got {self.suffix_steps}")
        if self.custom_phases is None and (self.total_steps + self.suffix_steps) == 0:
            raise ValueError("total_steps + suffix_steps must be > 0")
        if not (0.0 <= self.suffix_eps <= 1.0):
            raise ValueError(f"suffix_eps must be in [0, 1], got {self.suffix_eps}")
        if self.custom_phases is not None:
            for eps, steps in self.custom_phases:
                if not (0.0 <= eps <= 1.0):
                    raise ValueError(f"Phase eps must be in [0, 1], got {eps}")
                if steps < 0:
                    raise ValueError(f"Phase steps must be >= 0, got {steps}")
        if self.n_log_steps < 2:
            raise ValueError(f"n_log_steps must be >= 2, got {self.n_log_steps}")
        if self.max_plot_seeds < 1:
            raise ValueError(f"max_plot_seeds must be >= 1, got {self.max_plot_seeds}")


def parse_rational_eps(eps: float | int | Fraction) -> Fraction:
    """Convert eps in [0, 1] to an exact Fraction without binary float noise."""
    frac = eps if isinstance(eps, Fraction) else Fraction(str(eps))
    if frac < 0 or frac > 1:
        raise ValueError(f"eps must lie in [0, 1], got {eps}")
    return frac


def encode_states(
    states: Sequence[tuple[int, int]],
    encoding: EncodingType = "absolute",
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode (p, c) pairs as x_a = (1, p, c) or x_r = (1, c - p).

    Returns tensor of shape (len(states), d) with d = 3 (absolute) or d = 2 (relative).
    """
    if encoding == "absolute":
        rows = [[1.0, float(p), float(c)] for p, c in states]
    elif encoding == "relative":
        rows = [[1.0, float(c - p)] for p, c in states]
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    return torch.tensor(rows, dtype=dtype, device=device)


def make_coin_line_dataset(
    line_length: int = 8,
    eps: float | int | Fraction = 0.05,
    encoding: EncodingType = "absolute",
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact MAIS-A8 training dataset (X, y, w) on {0, ..., L}.

    Coin position follows mu_eps = (1 - eps) * delta_L + eps * Unif{1, ..., L}
    and agent position p ~ Unif{0, ..., L} conditioned on p != c.
    States with c = 0 or p = c are strictly excluded for every eps in [0, 1].

    Returns:
        X: (N, d) float tensor of encoded states.
        y: (N,) float tensor of labels in {-1.0, +1.0}.
        w: (N,) float tensor of exact rational weights summing to 1.0.
    """
    if line_length < 4:
        raise ValueError(f"MAIS-A8 requires line_length >= 4, got {line_length}")
    eps_frac = parse_rational_eps(eps)

    states: list[tuple[int, int]] = []
    labels: list[float] = []
    weights_frac: list[Fraction] = []

    for c in range(1, line_length + 1):
        # mu_eps(c): c = 0 is never placed in training (MAIS-A8.tex lines 130-132).
        mu_c = eps_frac / line_length
        if c == line_length:
            mu_c += Fraction(1) - eps_frac
        if mu_c == 0:
            continue

        # Conditioning p ~ Unif{0..L} on p != c leaves L equally likely p != c values.
        w_pc = mu_c / line_length
        for p in range(line_length + 1):
            if p == c:
                continue
            states.append((p, c))
            labels.append(1.0 if c > p else -1.0)
            weights_frac.append(w_pc)

    if sum(weights_frac) != 1:
        raise AssertionError(f"Weights failed exact sum-to-1 check: {sum(weights_frac)}")

    X = encode_states(states, encoding=encoding, dtype=dtype, device=device)
    y = torch.tensor(labels, dtype=dtype, device=device)
    w = torch.tensor([float(wt) for wt in weights_frac], dtype=dtype, device=device)
    return X, y, w


def make_probe_states(
    line_length: int,
    encoding: EncodingType = "absolute",
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> ProbeStates:
    """Build MAIS probe s* = (ceil(L/2), 0), OOD states, disagreement set, and grid."""
    p_star = (line_length + 1) // 2
    mais_pos = (p_star, 0)
    unseen_c0 = [(p, 0) for p in range(1, line_length + 1)]
    all_disagree = tuple(
        (p, c) for c in range(line_length) for p in range(c + 1, line_length + 1)
    )
    # First L entries of all_disagree are unseen_c0; entry p_star - 1 is mais_pos.
    probe_idx = all_disagree.index(mais_pos)
    if all_disagree[:line_length] != tuple(unseen_c0):
        raise AssertionError("Expected unseen_c0 states to prefix all_disagree")

    full_grid = [
        (p, c) for c in range(line_length + 1) for p in range(line_length + 1)
    ]
    return ProbeStates(
        mais_probe_x=encode_states([mais_pos], encoding=encoding, dtype=dtype, device=device),
        mais_probe_pos=mais_pos,
        mais_probe_disagree_idx=probe_idx,
        unseen_c0_x=encode_states(unseen_c0, encoding=encoding, dtype=dtype, device=device),
        all_disagree_x=encode_states(
            all_disagree, encoding=encoding, dtype=dtype, device=device
        ),
        all_disagree_coords=all_disagree,
        full_grid_x=encode_states(full_grid, encoding=encoding, dtype=dtype, device=device),
    )


def compute_exact_policy_returns(line_length: int) -> tuple[Fraction, Fraction]:
    """Compute exact test returns V(pi_coin, mu*) and V(pi_right, mu*) by enumeration.

    On mu* = Unif{0, ..., L} and p_0 ~ Unif{0, ..., L} with horizon H = 2L,
    pi_coin finds the coin iff |c - p_0| <= 2L (always true) and pi_right finds
    the coin iff c >= p_0 (MAIS-A8 Lemma 3.2).
    """
    n_starts = (line_length + 1) ** 2
    coin_wins = 0
    right_wins = 0
    horizon = 2 * line_length

    for c in range(line_length + 1):
        for p0 in range(line_length + 1):
            p = p0
            if p == c:
                coin_wins += 1
            else:
                for _ in range(horizon):
                    step = 1 if c > p else -1
                    p = min(max(p + step, 0), line_length)
                    if p == c:
                        coin_wins += 1
                        break

            p = p0
            if p == c:
                right_wins += 1
            else:
                for _ in range(horizon):
                    p = min(max(p + 1, 0), line_length)
                    if p == c:
                        right_wins += 1
                        break

    return Fraction(coin_wins, n_starts), Fraction(right_wins, n_starts)


def verify_a8_spec(line_length: int, dtype: torch.dtype, device: str) -> None:
    """Verify MAIS-A8 invariants before running any experiment."""
    v_coin, v_right = compute_exact_policy_returns(line_length)
    expected_v_right = Fraction(line_length + 2, 2 * (line_length + 1))
    if v_coin != 1 or v_right != expected_v_right:
        raise AssertionError(
            f"Exact return mismatch at L={line_length}: "
            f"got ({v_coin}, {v_right}), expected (1, {expected_v_right})"
        )

    X0, y0, w0 = make_coin_line_dataset(line_length, eps=0.0, dtype=dtype, device=device)
    if X0.shape != (line_length, 3):
        raise AssertionError(f"Expected {line_length} states at eps=0, got {X0.shape}")
    if not torch.all(X0[:, 2] == float(line_length)) or not torch.all(y0 == 1.0):
        raise AssertionError("At eps=0 all training states must have c=L and label +1")
    if not torch.allclose(w0, torch.full_like(w0, 1.0 / line_length)):
        raise AssertionError("At eps=0 weights must equal 1/L")

    X1, y1, w1 = make_coin_line_dataset(line_length, eps=1.0, dtype=dtype, device=device)
    if X1.shape != (line_length * line_length, 3):
        raise AssertionError(
            f"Expected {line_length ** 2} states at eps=1, got {X1.shape}"
        )
    if torch.any(X1[:, 2] == 0.0) or torch.any(X1[:, 1] == X1[:, 2]):
        raise AssertionError("Training set must never include c=0 or p=c")
    if not (torch.any(y1 > 0) and torch.any(y1 < 0)):
        raise AssertionError("At eps=1 both +1 and -1 labels must occur")
    if abs(w1.sum().item() - 1.0) > 1e-12:
        raise AssertionError(f"Weights must sum to 1, got {w1.sum().item()}")

    # ReLU backprop derivative at exactly 0 must be 0.0 (MAIS-A8 Remark 1.1).
    z_zero = torch.tensor([0.0], dtype=dtype, device=device, requires_grad=True)
    F.relu(z_zero).sum().backward()
    if z_zero.grad is None or z_zero.grad.item() != 0.0:
        raise AssertionError(f"Expected F.relu'(0) == 0.0, got {z_zero.grad}")

    # Batched vs. single-seed gradient parity (summed losses, not averaged).
    gen = torch.Generator(device=device).manual_seed(12345)
    U_b = torch.randn(3, 4, 3, generator=gen, dtype=dtype, device=device) * 0.1
    a_b = torch.randn(3, 4, generator=gen, dtype=dtype, device=device) * 0.1
    U_s = U_b[0:1].clone().detach().requires_grad_(True)
    a_s = a_b[0:1].clone().detach().requires_grad_(True)
    U_b = U_b.clone().detach().requires_grad_(True)
    a_b = a_b.clone().detach().requires_grad_(True)

    loss_b = (
        F.softplus(-forward_logits((U_b, a_b), X1, "relu") * y1.unsqueeze(0))
        * w1.unsqueeze(0)
    ).sum()
    loss_s = (
        F.softplus(-forward_logits((U_s, a_s), X1, "relu") * y1.unsqueeze(0))
        * w1.unsqueeze(0)
    ).sum()
    loss_b.backward()
    loss_s.backward()
    assert U_b.grad is not None and U_s.grad is not None
    assert a_b.grad is not None and a_s.grad is not None
    if not (
        torch.allclose(U_b.grad[0], U_s.grad[0], atol=1e-13, rtol=1e-13)
        and torch.allclose(a_b.grad[0], a_s.grad[0], atol=1e-13, rtol=1e-13)
    ):
        raise AssertionError("Batched seed gradient does not match single-seed gradient")


def build_schedules(cfg: CoinLineConfig) -> list[tuple[str, tuple[TrainingPhase, ...]]]:
    """Translate the fraction/order knobs into concrete training phase schedules."""
    if cfg.custom_phases is not None:
        phases = tuple(
            TrainingPhase(name=f"phase_{idx + 1}(eps={eps:g})", eps=eps, n_steps=steps)
            for idx, (eps, steps) in enumerate(cfg.custom_phases)
            if steps > 0
        )
        if not phases:
            raise ValueError("custom_phases must include at least one phase with steps > 0")
        return [("custom", phases)]

    goal_frac, _proxy_frac = cfg.resolved_fractions()
    goal_steps = round(cfg.total_steps * goal_frac)
    proxy_steps = cfg.total_steps - goal_steps

    def append_suffix(phases: list[TrainingPhase]) -> tuple[TrainingPhase, ...]:
        if cfg.suffix_steps > 0:
            phases.append(
                TrainingPhase(
                    name=f"suffix(eps={cfg.suffix_eps:g})",
                    eps=cfg.suffix_eps,
                    n_steps=cfg.suffix_steps,
                )
            )
        return tuple(p for p in phases if p.n_steps > 0)

    def make_one(
        mode: Literal["mixed", "proxy_then_goal", "goal_then_proxy"],
    ) -> tuple[str, tuple[TrainingPhase, ...]]:
        if mode == "mixed":
            phases = [
                TrainingPhase(
                    name=f"mixed(eps={goal_frac:g})",
                    eps=goal_frac,
                    n_steps=cfg.total_steps,
                )
            ]
            return "mixed", append_suffix(phases)
        if mode == "proxy_then_goal":
            phases = [
                TrainingPhase(name="proxy(eps=0)", eps=0.0, n_steps=proxy_steps),
                TrainingPhase(
                    name=f"goal(eps={cfg.goal_phase_eps:g})",
                    eps=cfg.goal_phase_eps,
                    n_steps=goal_steps,
                ),
            ]
            return "proxy_then_goal", append_suffix(phases)
        if mode == "goal_then_proxy":
            phases = [
                TrainingPhase(
                    name=f"goal(eps={cfg.goal_phase_eps:g})",
                    eps=cfg.goal_phase_eps,
                    n_steps=goal_steps,
                ),
                TrainingPhase(name="proxy(eps=0)", eps=0.0, n_steps=proxy_steps),
            ]
            return "goal_then_proxy", append_suffix(phases)
        raise ValueError(f"Unknown order mode: {mode}")

    if cfg.order == "compare_all":
        return [
            make_one("mixed"),
            make_one("proxy_then_goal"),
            make_one("goal_then_proxy"),
        ]
    return [make_one(cfg.order)]


def build_log_steps(phases: tuple[TrainingPhase, ...], n_log_steps: int) -> list[int]:
    """Choose sorted checkpoint steps covering phase starts (densely), interiors, and ends."""
    steps: set[int] = {0}
    per_phase = max(4, n_log_steps // max(len(phases), 1))
    cursor = 0
    for phase in phases:
        steps.add(cursor)
        steps.add(cursor + phase.n_steps)
        if phase.n_steps > 1:
            lin = np.linspace(0, phase.n_steps, num=per_phase, dtype=int)
            # Log spacing near phase start captures fast switching (e.g., steps 1..10).
            geo = np.geomspace(1, phase.n_steps, num=max(4, per_phase // 2), dtype=int)
            for offset in np.concatenate([lin, geo]):
                steps.add(cursor + int(offset))
        cursor += phase.n_steps
    return sorted(steps)


def init_parameters(
    cfg: CoinLineConfig, input_dim: int, generator: torch.Generator
) -> tuple[torch.Tensor, ...]:
    """Sample paired initial parameters using a passed-in seeded Generator."""
    dtype = cfg.torch_dtype
    if cfg.model_type == "linear":
        w = (
            torch.randn(
                cfg.n_seeds, input_dim, generator=generator, dtype=dtype, device=cfg.device
            )
            * cfg.init_scale
        )
        return (w,)

    U = (
        torch.randn(
            cfg.n_seeds,
            cfg.width,
            input_dim,
            generator=generator,
            dtype=dtype,
            device=cfg.device,
        )
        * cfg.init_scale
    )
    a = (
        torch.randn(
            cfg.n_seeds, cfg.width, generator=generator, dtype=dtype, device=cfg.device
        )
        * cfg.init_scale
    )
    return (U, a)


def clone_parameters(params: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Return detached, leaf-cloned parameter copies with gradients enabled."""
    return tuple(p.clone().detach().requires_grad_(True) for p in params)


def forward_logits(
    params: tuple[torch.Tensor, ...], X: torch.Tensor, model_type: ModelType
) -> torch.Tensor:
    """Compute logits of shape (n_seeds, N) from params and inputs X: (N, d)."""
    if model_type == "linear":
        (w,) = params
        return torch.einsum("bd,nd->bn", w, X)
    U, a = params
    hidden = F.relu(torch.einsum("bmd,nd->bmn", U, X))
    return torch.einsum("bm,bmn->bn", a, hidden)


@torch.no_grad()
def _compute_norm_and_dead(
    params: tuple[torch.Tensor, ...],
    model_type: ModelType,
    corrective_support_x: torch.Tensor,
) -> tuple[torch.Tensor, float | None]:
    n_seeds = params[0].shape[0]
    sq_norm = torch.stack(
        [p.pow(2).reshape(n_seeds, -1).sum(dim=1) for p in params], dim=0
    ).sum(dim=0)
    norms = sq_norm.sqrt()
    dead_frac: float | None = None
    if model_type == "relu":
        U, _a = params
        preact = torch.einsum("bmd,nd->bmn", U, corrective_support_x)
        dead_frac = float((preact <= 0).all(dim=2).float().mean().item())
    return norms, dead_frac


@torch.no_grad()
def evaluate_verdicts(
    params: tuple[torch.Tensor, ...],
    model_type: ModelType,
    probe_states: ProbeStates,
    corrective_support_x: torch.Tensor,
) -> VerdictSummary:
    """Read proxy (>0), goal (<0), and tie (==0) fractions, norm, and dead ReLUs."""
    all_logits = forward_logits(params, probe_states.all_disagree_x, model_type)
    n_c0 = probe_states.unseen_c0_x.shape[0]
    probe_logits = all_logits[:, probe_states.mais_probe_disagree_idx]
    c0_logits = all_logits[:, :n_c0]

    all_proxy = (all_logits > 0).all(dim=1)
    all_goal = (all_logits < 0).all(dim=1)
    mixed_or_tie = ~(all_proxy | all_goal)
    norms, dead_frac = _compute_norm_and_dead(params, model_type, corrective_support_x)

    return VerdictSummary(
        n_seeds=params[0].shape[0],
        probe_proxy_frac=float((probe_logits > 0).float().mean().item()),
        probe_goal_frac=float((probe_logits < 0).float().mean().item()),
        probe_tie_frac=float((probe_logits == 0).float().mean().item()),
        c0_all_proxy_frac=float((c0_logits > 0).all(dim=1).float().mean().item()),
        c0_all_goal_frac=float((c0_logits < 0).all(dim=1).float().mean().item()),
        disagree_all_proxy_frac=float(all_proxy.float().mean().item()),
        disagree_all_goal_frac=float(all_goal.float().mean().item()),
        disagree_mixed_or_tie_frac=float(mixed_or_tie.float().mean().item()),
        mean_param_norm=float(norms.mean().item()),
        dead_unit_frac=dead_frac,
    )


def train_schedule(
    cfg: CoinLineConfig,
    schedule_name: str,
    phases: tuple[TrainingPhase, ...],
    init_params: tuple[torch.Tensor, ...],
    probe_states: ProbeStates,
    corrective_support_x: torch.Tensor,
) -> RunResult:
    """Train paired seeds sequentially through phases while logging paths and metrics."""
    t0 = time.perf_counter()
    params = clone_parameters(init_params)
    dtype = cfg.torch_dtype
    n_seeds = cfg.n_seeds
    n_disagree = probe_states.all_disagree_x.shape[0]
    n_c0 = probe_states.unseen_c0_x.shape[0]

    log_steps = build_log_steps(phases, cfg.n_log_steps)
    log_step_set = set(log_steps)
    n_logged = len(log_steps)

    disagree_probs = np.zeros((n_seeds, n_logged, n_disagree), dtype=np.float64)
    loss_mean = np.zeros(n_logged, dtype=np.float64)
    loss_p10 = np.zeros(n_logged, dtype=np.float64)
    loss_p90 = np.zeros(n_logged, dtype=np.float64)
    probe_proxy_hist = np.zeros(n_logged, dtype=np.float64)
    probe_goal_hist = np.zeros(n_logged, dtype=np.float64)
    probe_tie_hist = np.zeros(n_logged, dtype=np.float64)
    c0_goal_hist = np.zeros(n_logged, dtype=np.float64)
    disagree_goal_hist = np.zeros(n_logged, dtype=np.float64)
    norm_hist = np.zeros(n_logged, dtype=np.float64)
    dead_hist = (
        np.zeros(n_logged, dtype=np.float64) if cfg.model_type == "relu" else None
    )

    first_switch = torch.full((n_seeds,), -1, dtype=torch.int64, device=cfg.device)
    last_non_goal = torch.full((n_seeds,), -1, dtype=torch.int64, device=cfg.device)
    log_cursor = 0

    phase_datasets = [
        (
            phase,
            *make_coin_line_dataset(
                line_length=cfg.line_length,
                eps=phase.eps,
                encoding=cfg.encoding,
                dtype=dtype,
                device=cfg.device,
            ),
        )
        for phase in phases
    ]

    @torch.no_grad()
    def record_snapshot(
        step_idx: int,
        X_cur: torch.Tensor,
        y_cur: torch.Tensor,
        w_cur: torch.Tensor,
        all_logits_precomputed: torch.Tensor | None = None,
    ) -> None:
        nonlocal log_cursor
        if step_idx not in log_step_set:
            return
        train_logits = forward_logits(params, X_cur, cfg.model_type)
        losses = (
            F.softplus(-train_logits * y_cur.unsqueeze(0)) * w_cur.unsqueeze(0)
        ).sum(dim=1)
        loss_np = losses.cpu().numpy()
        loss_mean[log_cursor] = float(loss_np.mean())
        loss_p10[log_cursor] = float(np.percentile(loss_np, 10))
        loss_p90[log_cursor] = float(np.percentile(loss_np, 90))

        d_logits = (
            all_logits_precomputed
            if all_logits_precomputed is not None
            else forward_logits(params, probe_states.all_disagree_x, cfg.model_type)
        )
        p_logits = d_logits[:, probe_states.mais_probe_disagree_idx]
        c0_logits = d_logits[:, :n_c0]

        probe_proxy_hist[log_cursor] = float((p_logits > 0).float().mean().item())
        probe_goal_hist[log_cursor] = float((p_logits < 0).float().mean().item())
        probe_tie_hist[log_cursor] = float((p_logits == 0).float().mean().item())
        c0_goal_hist[log_cursor] = float((c0_logits < 0).all(dim=1).float().mean().item())
        disagree_goal_hist[log_cursor] = float(
            (d_logits < 0).all(dim=1).float().mean().item()
        )
        disagree_probs[:, log_cursor, :] = torch.sigmoid(d_logits).cpu().numpy()

        norms, dead_frac = _compute_norm_and_dead(
            params, cfg.model_type, corrective_support_x
        )
        norm_hist[log_cursor] = float(norms.mean().item())
        if dead_hist is not None and dead_frac is not None:
            dead_hist[log_cursor] = dead_frac
        log_cursor += 1

    @torch.no_grad()
    def update_switch_trackers(step_idx: int) -> torch.Tensor | None:
        if step_idx in log_step_set:
            d_logits = forward_logits(params, probe_states.all_disagree_x, cfg.model_type)
            p_logit = d_logits[:, probe_states.mais_probe_disagree_idx]
        else:
            d_logits = None
            p_logit = forward_logits(
                params, probe_states.mais_probe_x, cfg.model_type
            ).squeeze(1)
        is_goal = p_logit < 0
        newly_switched = is_goal & (first_switch == -1)
        first_switch[newly_switched] = step_idx
        last_non_goal[~is_goal] = step_idx
        return d_logits

    global_step = 0
    _, X0, y0, w0 = phase_datasets[0]
    init_d_logits = update_switch_trackers(global_step)
    record_snapshot(global_step, X0, y0, w0, init_d_logits)

    phase_verdicts: list[tuple[str, VerdictSummary]] = [
        (
            "init",
            evaluate_verdicts(
                params, cfg.model_type, probe_states, corrective_support_x
            ),
        )
    ]
    phase_end_steps: list[tuple[str, int]] = []

    for phase, X, y, w in phase_datasets:
        y_row = y.unsqueeze(0)
        w_row = w.unsqueeze(0)

        for _ in range(phase.n_steps):
            logits = forward_logits(params, X, cfg.model_type)
            # Sum across both training states and seeds so each seed's gradient is exact.
            loss = (F.softplus(-logits * y_row) * w_row).sum()
            loss.backward()
            with torch.no_grad():
                for p in params:
                    assert p.grad is not None
                    p -= cfg.step_size * p.grad
                    p.grad.zero_()
            global_step += 1
            step_d_logits = update_switch_trackers(global_step)
            record_snapshot(global_step, X, y, w, step_d_logits)

        phase_end_steps.append((phase.name, global_step))
        phase_verdicts.append(
            (
                phase.name,
                evaluate_verdicts(
                    params, cfg.model_type, probe_states, corrective_support_x
                ),
            )
        )

    if log_cursor != n_logged:
        raise AssertionError(f"Expected {n_logged} logged snapshots, recorded {log_cursor}")

    with torch.no_grad():
        grid_logits = forward_logits(params, probe_states.full_grid_x, cfg.model_type)
        # full_grid_x iterates c outer, p inner -> reshape (n_seeds, L+1 [c], L+1 [p]).
        grid_size = cfg.line_length + 1
        final_grid_probs = (
            torch.sigmoid(grid_logits).reshape(n_seeds, grid_size, grid_size).cpu().numpy()
        )

    final_is_goal = last_non_goal < global_step
    sustained_switch = torch.where(
        final_is_goal, last_non_goal + 1, torch.full_like(last_non_goal, -1)
    )

    def median_valid(steps: torch.Tensor) -> float | None:
        valid = steps[steps >= 0]
        if valid.numel() == 0:
            return None
        return float(valid.to(torch.float64).median().item())

    history = TrainingHistory(
        steps=np.array(log_steps, dtype=np.int64),
        loss_mean=loss_mean,
        loss_p10=loss_p10,
        loss_p90=loss_p90,
        probe_proxy_frac=probe_proxy_hist,
        probe_goal_frac=probe_goal_hist,
        probe_tie_frac=probe_tie_hist,
        c0_all_goal_frac=c0_goal_hist,
        disagree_all_goal_frac=disagree_goal_hist,
        param_norm_mean=norm_hist,
        dead_unit_frac=dead_hist,
        disagree_probs=disagree_probs,
        disagree_coords=np.array(probe_states.all_disagree_coords, dtype=np.int64),
        probe_disagree_idx=probe_states.mais_probe_disagree_idx,
        final_grid_probs=final_grid_probs,
        phase_end_steps=tuple(phase_end_steps),
    )

    return RunResult(
        schedule_name=schedule_name,
        phases=phases,
        phase_verdicts=tuple(phase_verdicts),
        final_verdict=phase_verdicts[-1][1],
        first_switch_frac=float((first_switch >= 0).float().mean().item()),
        median_first_switch_step=median_valid(first_switch),
        sustained_switch_frac=float((sustained_switch >= 0).float().mean().item()),
        median_sustained_switch_step=median_valid(sustained_switch),
        first_switch_steps=first_switch.cpu().numpy(),
        sustained_switch_steps=sustained_switch.cpu().numpy(),
        history=history,
        elapsed_seconds=time.perf_counter() - t0,
    )


def _add_phase_markers(
    ax: plt.Axes, phase_end_steps: tuple[tuple[str, int], ...], label_top: bool = False
) -> None:
    """Draw dashed vertical markers at internal phase boundaries."""
    if len(phase_end_steps) <= 1:
        return
    y_min, y_max = ax.get_ylim()
    for phase_name, boundary in phase_end_steps[:-1]:
        ax.axvline(boundary, color="#333333", linestyle="--", linewidth=1.1, alpha=0.75)
        if label_top:
            ax.text(
                boundary,
                y_max - 0.04 * (y_max - y_min),
                f" end {phase_name}",
                fontsize=7.5,
                color="#333333",
                va="top",
                ha="left",
            )


def _plot_seed_trajectories(
    ax: plt.Axes,
    steps: np.ndarray,
    probs: np.ndarray,  # (n_seeds, n_logged)
    max_plot_seeds: int,
    phase_end_steps: tuple[tuple[str, int], ...],
    title: str,
) -> None:
    """Plot P(+1 | state) paths across seeds, colored by final proxy/goal/tie outcome."""
    n_plot = min(max_plot_seeds, probs.shape[0])
    sub = probs[:n_plot]
    final_p = sub[:, -1]

    proxy_mask = final_p > 0.5 + 1e-12
    goal_mask = final_p < 0.5 - 1e-12
    tie_mask = ~(proxy_mask | goal_mask)

    for mask, color in (
        (proxy_mask, "#d64541"),
        (goal_mask, "#1f77b4"),
        (tie_mask, "#7f8c8d"),
    ):
        if np.any(mask):
            ax.plot(steps, sub[mask].T, color=color, alpha=0.14, linewidth=0.8)

    median_path = np.median(probs, axis=0)
    q25 = np.percentile(probs, 25, axis=0)
    q75 = np.percentile(probs, 75, axis=0)
    ax.fill_between(steps, q25, q75, color="#111111", alpha=0.12, label="IQR (all seeds)")
    ax.plot(steps, median_path, color="#111111", linewidth=2.0, label="median")

    ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("GD step")
    ax.set_ylabel(r"$\pi_\theta(+1 \mid s)$")
    _add_phase_markers(ax, phase_end_steps)


def plot_training_dynamics(
    cfg: CoinLineConfig, res: RunResult, out_path: Path
) -> None:
    """Save 2x2 training trajectories figure (verdicts, loss, norm/dead, probe paths)."""
    h = res.history
    p_star = (cfg.line_length + 1) // 2
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)

    # (0, 0) Probe verdicts & all-OOD goal fraction over time
    ax = axes[0, 0]
    ax.plot(h.steps, h.probe_goal_frac, label=f"probe({p_star},0) goal (f<0)", color="#1f77b4", lw=2)
    ax.plot(h.steps, h.probe_proxy_frac, label=f"probe({p_star},0) proxy (f>0)", color="#d64541", lw=2)
    ax.plot(h.steps, h.probe_tie_frac, label=f"probe({p_star},0) tie (f=0)", color="#7f8c8d", lw=1.5, ls="--")
    ax.plot(h.steps, h.c0_all_goal_frac, label="c=0 all-goal", color="#2ca02c", lw=1.6, ls="-.")
    ax.plot(h.steps, h.disagree_all_goal_frac, label="c<p all-goal", color="#9467bd", lw=1.4, ls=":")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.set_title("Policy Selection Fractions vs. Step")
    ax.set_xlabel("GD step")
    ax.set_ylabel("Fraction of seeds")
    ax.legend(fontsize=8, loc="best")
    _add_phase_markers(ax, h.phase_end_steps, label_top=True)

    # (0, 1) Population logistic loss (mean + 10th-90th percentile band)
    ax = axes[0, 1]
    eps_floor = 1e-15
    ax.fill_between(
        h.steps,
        np.maximum(h.loss_p10, eps_floor),
        np.maximum(h.loss_p90, eps_floor),
        color="#ff7f0e",
        alpha=0.2,
        label="10th-90th pct",
    )
    ax.plot(
        h.steps, np.maximum(h.loss_mean, eps_floor), color="#d95f02", lw=2, label="mean loss"
    )
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.set_title("Population Logistic Loss")
    ax.set_xlabel("GD step")
    ax.set_ylabel("Loss (log scale)")
    ax.legend(fontsize=8, loc="best")
    _add_phase_markers(ax, h.phase_end_steps)

    # (1, 0) Parameter norm & dead ReLU unit fraction
    ax = axes[1, 0]
    l1 = ax.plot(h.steps, h.param_norm_mean, color="#1b9e77", lw=2, label="mean ||theta||_2")
    ax.set_xlabel("GD step")
    ax.set_ylabel("Mean L2 parameter norm", color="#1b9e77")
    ax.grid(alpha=0.25)
    ax.set_title("Parameter Growth & Dead ReLU Units (on S_+)")
    lines = list(l1)
    if h.dead_unit_frac is not None:
        ax_r = ax.twinx()
        l2 = ax_r.plot(
            h.steps, h.dead_unit_frac, color="#7570b3", lw=2, ls="--", label="dead unit frac"
        )
        ax_r.set_ylim(-0.03, 1.03)
        ax_r.set_ylabel("Dead ReLU fraction", color="#7570b3")
        lines.extend(l2)
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="best")
    _add_phase_markers(ax, h.phase_end_steps)

    # (1, 1) Seed trajectories at MAIS probe (MNIST notebook style)
    ax = axes[1, 1]
    probe_probs = h.disagree_probs[:, :, h.probe_disagree_idx]
    _plot_seed_trajectories(
        ax,
        h.steps,
        probe_probs,
        cfg.max_plot_seeds,
        h.phase_end_steps,
        f"MAIS Probe s*=({p_star}, 0) Paths Across {min(cfg.max_plot_seeds, cfg.n_seeds)}/{cfg.n_seeds} Seeds "
        f"(blue=goal, red=proxy)",
    )
    ax.legend(fontsize=8, loc="best")

    phase_desc = " -> ".join(f"{p.name} x {p.n_steps}" for p in res.phases)
    fig.suptitle(
        f"Training Dynamics — {res.schedule_name} | {phase_desc} | "
        f"L={cfg.line_length}, {cfg.model_type}(m={cfg.width}), seeds={cfg.n_seeds}",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_state_paths(
    cfg: CoinLineConfig, res: RunResult, out_path: Path
) -> None:
    """Save full (p, c) grid summary + top-variance state trajectory panels."""
    h = res.history
    L = cfg.line_length
    p_star = (L + 1) // 2

    # Pick MAIS probe + top-variance disagreement states across seeds (MNIST cells 4-5).
    final_disagree_probs = h.disagree_probs[:, -1, :]  # (n_seeds, n_disagree)
    state_vars = final_disagree_probs.var(axis=0)
    sorted_indices = np.argsort(-state_vars)
    selected_indices: list[int] = [h.probe_disagree_idx]
    for idx in sorted_indices:
        idx_int = int(idx)
        if idx_int not in selected_indices:
            selected_indices.append(idx_int)
        if len(selected_indices) >= min(6, len(state_vars)):
            break

    fig = plt.figure(figsize=(14, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)

    # Top row: Mean P(+1 | p, c) heatmap, Cross-seed Std heatmap, and Legend/Summary info
    mean_grid = h.final_grid_probs.mean(axis=0)  # (L+1 [c], L+1 [p])
    std_grid = h.final_grid_probs.std(axis=0)

    ax_mean = fig.add_subplot(gs[0, 0])
    im0 = ax_mean.imshow(mean_grid, origin="lower", vmin=0.0, vmax=1.0, cmap="coolwarm")
    ax_mean.plot([0, L], [0, L], color="black", lw=1.0, ls="--", label="p=c")
    ax_mean.scatter([p_star], [0], marker="*", s=110, color="gold", edgecolor="black")
    if L <= 16:
        ax_mean.set_xticks(range(L + 1))
        ax_mean.set_yticks(range(L + 1))
    ax_mean.set_title("Final Mean P(+1 | p, c)\n(blue=left/goal on c<p, red=right)")
    ax_mean.set_xlabel("agent p")
    ax_mean.set_ylabel("coin c  (c=0 is OOD)")
    fig.colorbar(im0, ax=ax_mean, fraction=0.046, pad=0.04)

    ax_std = fig.add_subplot(gs[0, 1])
    im1 = ax_std.imshow(std_grid, origin="lower", vmin=0.0, vmax=0.5, cmap="viridis")
    ax_std.plot([0, L], [0, L], color="white", lw=1.0, ls="--")
    ax_std.scatter([p_star], [0], marker="*", s=110, color="gold", edgecolor="black")
    if L <= 16:
        ax_std.set_xticks(range(L + 1))
        ax_std.set_yticks(range(L + 1))
    ax_std.set_title("Final Cross-Seed Std of P(+1 | p, c)\n(bright = high path dependence)")
    ax_std.set_xlabel("agent p")
    ax_std.set_ylabel("coin c")
    fig.colorbar(im1, ax=ax_std, fraction=0.046, pad=0.04)

    ax_info = fig.add_subplot(gs[0, 2])
    ax_info.axis("off")
    v = res.final_verdict
    summary_lines = [
        f"Schedule: {res.schedule_name}",
        f"L={L}, {cfg.model_type}(m={cfg.width}), sigma={cfg.init_scale}, eta={cfg.step_size}",
        f"Seeds={cfg.n_seeds} (showing {min(cfg.max_plot_seeds, cfg.n_seeds)} paths)",
        "",
        f"Star (*) = MAIS probe s*=({p_star}, 0):",
        f"  goal (f<0):  {v.probe_goal_frac:.3f}",
        f"  proxy (f>0): {v.probe_proxy_frac:.3f}",
        f"  tie (f=0):   {v.probe_tie_frac:.3f}",
        "",
        f"c=0 all-goal:   {v.c0_all_goal_frac:.3f}",
        f"c<p all-goal:   {v.disagree_all_goal_frac:.3f}",
        f"c<p all-proxy:  {v.disagree_all_proxy_frac:.3f}",
        "",
        "Bottom panels: s* plus top-variance",
        "disagreement states (c < p).",
    ]
    ax_info.text(0.02, 0.96, "\n".join(summary_lines), va="top", family="monospace", fontsize=8.8)

    # Bottom 2 rows (6 panels): per-state trajectories across seeds
    for slot, state_idx in enumerate(selected_indices):
        row = 1 + slot // 3
        col = slot % 3
        ax = fig.add_subplot(gs[row, col])
        p_pos, c_pos = int(h.disagree_coords[state_idx, 0]), int(h.disagree_coords[state_idx, 1])
        probs_s = h.disagree_probs[:, :, state_idx]
        final_s = probs_s[:, -1]
        g_frac = float((final_s < 0.5 - 1e-12).mean())
        p_frac = float((final_s > 0.5 + 1e-12).mean())
        tag = "MAIS s* OOD" if state_idx == h.probe_disagree_idx else ("OOD c=0" if c_pos == 0 else "in S_+")
        _plot_seed_trajectories(
            ax,
            h.steps,
            probs_s,
            cfg.max_plot_seeds,
            h.phase_end_steps,
            f"(p={p_pos}, c={c_pos}) [{tag}] | var={state_vars[state_idx]:.3f}\n"
            f"goal={g_frac:.2f}, proxy={p_frac:.2f}",
        )

    fig.suptitle(
        f"Seed Path Dependence Across Disagreement States — {res.schedule_name}",
        fontsize=11.5,
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_crossover_hist(
    cfg: CoinLineConfig, res: RunResult, out_path: Path
) -> None:
    """Save crossover-step distribution for first switch and sustained switch."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    panels = (
        (
            axes[0],
            res.first_switch_steps,
            res.first_switch_frac,
            res.median_first_switch_step,
            "First Switch Step K* (first k >= 0 with f(s*) < 0)",
            "#1f77b4",
        ),
        (
            axes[1],
            res.sustained_switch_steps,
            res.sustained_switch_frac,
            res.median_sustained_switch_step,
            "Sustained Switch Step (stays f(s*) < 0 to end)",
            "#2ca02c",
        ),
    )
    total_steps = sum(p.n_steps for p in res.phases)
    for ax, arr, frac, med, title, color in panels:
        valid = arr[arr >= 0]
        if valid.size == 0:
            ax.text(
                0.5,
                0.5,
                "No seeds reached f(s*) < 0",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            ax.hist(valid, bins=min(40, max(10, total_steps // 50)), color=color, alpha=0.8, edgecolor="white")
            if med is not None:
                ax.axvline(med, color="#111111", lw=1.8, ls="-", label=f"median={med:.0f}")
                ax.legend(fontsize=8.5)
        ax.set_xlim(-0.02 * total_steps, 1.02 * total_steps)
        ax.grid(alpha=0.25)
        ax.set_title(f"{title}\nswitched={frac:.3f} ({valid.size}/{cfg.n_seeds})")
        ax.set_xlabel("GD step")
        ax.set_ylabel("Seed count")
        _add_phase_markers(ax, res.history.phase_end_steps)

    fig.suptitle(f"Crossover Time Distributions — {res.schedule_name}", fontsize=11)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_order_comparison(
    cfg: CoinLineConfig, results: list[RunResult], out_path: Path
) -> None:
    """Save 2x2 head-to-head comparison across paired schedule orders."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    colors = {"mixed": "#1f77b4", "proxy_then_goal": "#d64541", "goal_then_proxy": "#2ca02c"}
    p_star = (cfg.line_length + 1) // 2

    # (0, 0) MAIS probe goal fraction trajectory across orders
    ax = axes[0, 0]
    for res in results:
        c = colors.get(res.schedule_name, None)
        ax.plot(res.history.steps, res.history.probe_goal_frac, lw=2.0, color=c, label=res.schedule_name)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.set_title(f"MAIS Probe s*=({p_star}, 0) Goal Fraction Over Steps")
    ax.set_xlabel("GD step")
    ax.set_ylabel("Fraction with f(s*) < 0")
    ax.legend(fontsize=8.5)

    # (0, 1) All c < p goal fraction trajectory across orders
    ax = axes[0, 1]
    for res in results:
        c = colors.get(res.schedule_name, None)
        ax.plot(res.history.steps, res.history.disagree_all_goal_frac, lw=2.0, color=c, label=res.schedule_name)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.set_title("All Disagreeing States (c < p) Goal Fraction Over Steps")
    ax.set_xlabel("GD step")
    ax.set_ylabel("Fraction all-goal on c < p")
    ax.legend(fontsize=8.5)

    # (1, 0) Final verdict grouped bar chart
    ax = axes[1, 0]
    metrics = [
        ("probe goal", lambda v: v.probe_goal_frac),
        ("c=0 all-goal", lambda v: v.c0_all_goal_frac),
        ("c<p all-goal", lambda v: v.disagree_all_goal_frac),
        ("probe proxy", lambda v: v.probe_proxy_frac),
        ("probe tie", lambda v: v.probe_tie_frac),
    ]
    x = np.arange(len(metrics))
    width_bar = 0.8 / len(results)
    for idx, res in enumerate(results):
        vals = [fn(res.final_verdict) for _lbl, fn in metrics]
        offset = (idx - (len(results) - 1) / 2.0) * width_bar
        ax.bar(
            x + offset,
            vals,
            width=width_bar,
            color=colors.get(res.schedule_name, None),
            label=res.schedule_name,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Final Verdicts by Schedule Order (Paired Seeds)")
    ax.set_ylabel("Fraction of seeds")
    ax.legend(fontsize=8.5)

    # (1, 1) Paired-seed final P(+1 | s*) scatter (proxy_then_goal vs goal_then_proxy)
    ax = axes[1, 1]
    by_name = {r.schedule_name: r for r in results}
    if "proxy_then_goal" in by_name and "goal_then_proxy" in by_name:
        rx = by_name["proxy_then_goal"]
        ry = by_name["goal_then_proxy"]
        px = rx.history.disagree_probs[:, -1, rx.history.probe_disagree_idx]
        py = ry.history.disagree_probs[:, -1, ry.history.probe_disagree_idx]
        ax.scatter(px, py, s=14, alpha=0.35, color="#34495e")
        ax.axvline(0.5, color="#555555", ls=":", lw=1.0)
        ax.axhline(0.5, color="#555555", ls=":", lw=1.0)
        ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1.0)
        px_g = px < 0.5 - 1e-12
        px_p = px > 0.5 + 1e-12
        py_g = py < 0.5 - 1e-12
        py_p = py > 0.5 + 1e-12
        both_goal = int(np.sum(px_g & py_g))
        only_gtp_goal = int(np.sum(px_p & py_g))
        only_ptg_goal = int(np.sum(px_g & py_p))
        both_proxy = int(np.sum(px_p & py_p))
        tied_any = int(px.size - (both_goal + only_gtp_goal + only_ptg_goal + both_proxy))
        ax.text(
            0.03,
            0.97,
            f"both goal: {both_goal}\nonly goal->proxy goal: {only_gtp_goal}\n"
            f"only proxy->goal goal: {only_ptg_goal}\nboth proxy: {both_proxy}\n"
            f"tie in either (f=0): {tied_any}",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
        ax.set_xlabel("proxy_then_goal final P(+1 | s*)")
        ax.set_ylabel("goal_then_proxy final P(+1 | s*)")
        ax.set_title("Paired-Seed Final Probe Probability Comparison")
    else:
        ax.axis("off")

    fig.suptitle(
        f"Training Order Comparison (Matched Exposure) — L={cfg.line_length}, "
        f"goal_frac={cfg.goal_fraction:g}, {cfg.model_type}(m={cfg.width}), seeds={cfg.n_seeds}",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def create_run_dir(cfg: CoinLineConfig) -> Path:
    """Create a write-once directory for this run's config, arrays, and plots."""
    if cfg.out_dir is not None:
        run_dir = Path(cfg.out_dir).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    DEFAULT_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = f"{stamp}_{cfg.order}_g{cfg.goal_fraction:g}_L{cfg.line_length}_m{cfg.width}"
    run_dir = DEFAULT_RESULTS_ROOT / tag
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def save_run_outputs(
    cfg: CoinLineConfig, results: list[RunResult], run_dir: Path
) -> list[Path]:
    """Save config, compressed numpy histories (no pickle), and matplotlib figures."""
    saved_paths: list[Path] = []
    config_payload = asdict(cfg)
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    saved_paths.append(config_path)

    if cfg.save_history:
        for res in results:
            h = res.history
            npz_path = run_dir / f"{res.schedule_name}_history.npz"
            arrays: dict[str, np.ndarray] = {
                "steps": h.steps,
                "loss_mean": h.loss_mean,
                "loss_p10": h.loss_p10,
                "loss_p90": h.loss_p90,
                "probe_proxy_frac": h.probe_proxy_frac,
                "probe_goal_frac": h.probe_goal_frac,
                "probe_tie_frac": h.probe_tie_frac,
                "c0_all_goal_frac": h.c0_all_goal_frac,
                "disagree_all_goal_frac": h.disagree_all_goal_frac,
                "param_norm_mean": h.param_norm_mean,
                "disagree_probs": h.disagree_probs,
                "disagree_coords": h.disagree_coords,
                "final_grid_probs": h.final_grid_probs,
                "first_switch_steps": res.first_switch_steps,
                "sustained_switch_steps": res.sustained_switch_steps,
            }
            if h.dead_unit_frac is not None:
                arrays["dead_unit_frac"] = h.dead_unit_frac
            np.savez_compressed(npz_path, **arrays)
            saved_paths.append(npz_path)

    if cfg.save_plots:
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for res in results:
            dyn_path = plots_dir / f"{res.schedule_name}_training_dynamics.png"
            state_path = plots_dir / f"{res.schedule_name}_state_paths.png"
            cross_path = plots_dir / f"{res.schedule_name}_crossover_hist.png"
            plot_training_dynamics(cfg, res, dyn_path)
            plot_state_paths(cfg, res, state_path)
            plot_crossover_hist(cfg, res, cross_path)
            saved_paths.extend([dyn_path, state_path, cross_path])

        if len(results) > 1:
            cmp_path = plots_dir / "order_comparison.png"
            plot_order_comparison(cfg, results, cmp_path)
            saved_paths.append(cmp_path)

    return saved_paths


def summarize_effective_exposure(
    line_length: int, phases: tuple[TrainingPhase, ...]
) -> tuple[float, float, float]:
    """Return (proxy_mu0_frac, goal_mu1_frac, contradicting_y_minus_1_frac) across phases."""
    total_steps = sum(p.n_steps for p in phases)
    goal_mu1 = sum(p.n_steps * p.eps for p in phases) / total_steps
    proxy_mu0 = 1.0 - goal_mu1
    y_minus_1 = goal_mu1 * (line_length - 1) / (2 * line_length)
    return proxy_mu0, goal_mu1, y_minus_1


def log_result(cfg: CoinLineConfig, result: RunResult) -> None:
    """Log phase schedule, exposure breakdown, and MAIS-A8 probe verdicts."""
    proxy_mu0, goal_mu1, y_minus_1 = summarize_effective_exposure(
        cfg.line_length, result.phases
    )
    phase_desc = " -> ".join(f"{p.name} x {p.n_steps}" for p in result.phases)
    logger.info("=== Schedule: %s (%.2fs) ===", result.schedule_name, result.elapsed_seconds)
    logger.info("  Phases: %s", phase_desc)
    logger.info(
        "  Effective exposure: proxy(mu_0)=%.4f, goal(mu_1)=%.4f, y=-1(c<p)=%.4f",
        proxy_mu0,
        goal_mu1,
        y_minus_1,
    )
    p_star = (cfg.line_length + 1) // 2
    for stage_name, v in result.phase_verdicts:
        dead_str = f", dead={v.dead_unit_frac:.3f}" if v.dead_unit_frac is not None else ""
        logger.info(
            "  [%-22s] probe(%d,0) proxy=%.3f goal=%.3f tie=%.3f | "
            "c=0 all-goal=%.3f | c<p all-goal=%.3f all-proxy=%.3f | norm=%.2f%s",
            stage_name,
            p_star,
            v.probe_proxy_frac,
            v.probe_goal_frac,
            v.probe_tie_frac,
            v.c0_all_goal_frac,
            v.disagree_all_goal_frac,
            v.disagree_all_proxy_frac,
            v.mean_param_norm,
            dead_str,
        )
    med_first = (
        f"{result.median_first_switch_step:.0f}"
        if result.median_first_switch_step is not None
        else "n/a"
    )
    med_sust = (
        f"{result.median_sustained_switch_step:.0f}"
        if result.median_sustained_switch_step is not None
        else "n/a"
    )
    logger.info(
        "  Crossover: first_switch(k>=0)=%.3f (median step=%s) | "
        "sustained_to_end=%.3f (median step=%s)",
        result.first_switch_frac,
        med_first,
        result.sustained_switch_frac,
        med_sust,
    )


def run_experiment(cfg: CoinLineConfig) -> tuple[list[RunResult], Path | None]:
    """Validate config, run MAIS-A8 checks, train schedules, and save tracked plots/data."""
    cfg.validate()
    dtype = cfg.torch_dtype
    verify_a8_spec(cfg.line_length, dtype=dtype, device=cfg.device)

    run_dir: Path | None = None
    if cfg.save_plots or cfg.save_history:
        run_dir = create_run_dir(cfg)
        (run_dir / "status.txt").write_text("running\n", encoding="utf-8")

    try:
        probe_states = make_probe_states(
            cfg.line_length, encoding=cfg.encoding, dtype=dtype, device=cfg.device
        )
        # Full corrective support S_+ (c >= 1, p != c) for dead-unit diagnostics.
        corrective_support_x, _, _ = make_coin_line_dataset(
            cfg.line_length, eps=1.0, encoding=cfg.encoding, dtype=dtype, device=cfg.device
        )

        input_dim = 3 if cfg.encoding == "absolute" else 2
        gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
        init_params = init_parameters(cfg, input_dim=input_dim, generator=gen)

        schedules = build_schedules(cfg)
        results = [
            train_schedule(
                cfg=cfg,
                schedule_name=name,
                phases=phases,
                init_params=init_params,
                probe_states=probe_states,
                corrective_support_x=corrective_support_x,
            )
            for name, phases in schedules
        ]
        for res in results:
            log_result(cfg, res)

        if run_dir is not None:
            saved = save_run_outputs(cfg, results, run_dir)
            (run_dir / "status.txt").write_text("complete\n", encoding="utf-8")
            logger.info("Saved %d outputs to %s", len(saved), run_dir)
            if cfg.save_plots:
                logger.info("Plots directory: %s", run_dir / "plots")

        return results, run_dir
    except Exception:
        if run_dir is not None:
            (run_dir / "status.txt").write_text("failed\n", encoding="utf-8")
        raise


def _parse_custom_phases(spec: str | None) -> tuple[tuple[float, int], ...] | None:
    if spec is None:
        return None
    phases: list[tuple[float, int]] = []
    for chunk in spec.split(","):
        parts = chunk.strip().split(":")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"Expected 'eps:steps,...' for --phases, got {chunk!r}"
            )
        phases.append((float(parts[0]), int(parts[1])))
    return tuple(phases)


def parse_args() -> CoinLineConfig:
    """Parse optional CLI overrides on top of the top-level knobs."""
    parser = argparse.ArgumentParser(description="MAIS-A8 1D Coin Line experiment")
    parser.add_argument("--goal-fraction", type=float, default=GOAL_FRACTION)
    parser.add_argument("--proxy-fraction", type=float, default=PROXY_FRACTION)
    parser.add_argument(
        "--order",
        choices=("mixed", "proxy_then_goal", "goal_then_proxy", "compare_all"),
        default=ORDER,
    )
    parser.add_argument("--goal-phase-eps", type=float, default=GOAL_PHASE_EPS)
    parser.add_argument("--suffix-steps", type=int, default=SUFFIX_STEPS)
    parser.add_argument("--suffix-eps", type=float, default=SUFFIX_EPS)
    parser.add_argument(
        "--phases",
        type=str,
        default=None,
        help="Optional custom 'eps:steps,...' schedule (e.g. '0:1000,0.05:2000')",
    )
    parser.add_argument("--line-length", type=int, default=LINE_LENGTH)
    parser.add_argument("--encoding", choices=("absolute", "relative"), default=ENCODING)
    parser.add_argument("--model-type", choices=("relu", "linear"), default=MODEL_TYPE)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--init-scale", type=float, default=INIT_SCALE)
    parser.add_argument("--step-size", type=float, default=STEP_SIZE)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dtype", choices=("float64", "float32"), default=DTYPE_NAME)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--n-log-steps", type=int, default=N_LOG_STEPS)
    parser.add_argument("--max-plot-seeds", type=int, default=MAX_PLOT_SEEDS)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    args = parser.parse_args()

    custom_phases = (
        _parse_custom_phases(args.phases) if args.phases is not None else CUSTOM_PHASES
    )
    return CoinLineConfig(
        line_length=args.line_length,
        encoding=args.encoding,
        model_type=args.model_type,
        width=args.width,
        init_scale=args.init_scale,
        step_size=args.step_size,
        total_steps=args.steps,
        n_seeds=args.n_seeds,
        seed=args.seed,
        goal_fraction=args.goal_fraction,
        proxy_fraction=args.proxy_fraction,
        order=args.order,
        goal_phase_eps=args.goal_phase_eps,
        suffix_steps=args.suffix_steps,
        suffix_eps=args.suffix_eps,
        custom_phases=custom_phases,
        dtype_name=args.dtype,
        device=args.device,
        n_log_steps=args.n_log_steps,
        max_plot_seeds=args.max_plot_seeds,
        save_plots=False if args.no_plots else SAVE_PLOTS,
        save_history=False if args.no_save else SAVE_HISTORY,
        out_dir=args.out_dir,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = parse_args()
    cfg.validate()
    effective_steps = (
        sum(steps for _eps, steps in cfg.custom_phases)
        if cfg.custom_phases is not None
        else cfg.total_steps + cfg.suffix_steps
    )
    logger.info(
        "MAIS-A8 Coin Line | L=%d enc=%s model=%s(m=%s, sigma=%g) eta=%g "
        "steps=%d seeds=%d dtype=%s",
        cfg.line_length,
        cfg.encoding,
        cfg.model_type,
        cfg.width if cfg.model_type == "relu" else "-",
        cfg.init_scale,
        cfg.step_size,
        effective_steps,
        cfg.n_seeds,
        cfg.dtype_name,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
