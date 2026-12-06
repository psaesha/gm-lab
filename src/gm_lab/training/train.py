"""
Training many seeds at once by full-batch gradient descent
----------------------------------------------------------
train_schedule runs θ_{k+1} = θ_k − η·∇L(θ_k) on the exact training weights (MAIS-A8.tex:54-57)
through a sequence of phases, for every seed at once, and records what the readouts need.
It takes no random generator: given its start, training is deterministic.

What it does:
- Steps are numbered globally across phases. Each step computes both gradients at θ_k, then
  updates every weight together.
- The coin-at-0 states (the first n_coin_at_zero rows of watched.coin_left) ride in every
  training forward pass with weight 0, so a fresh SignTracker per phase sees their outputs at
  every step from the phase's start to after its last update.
- At each checkpoint step (checkpoint k = weights after exactly k updates) it records: outputs
  at every coin-left state, each phase's training loss, weight norms, dead units on each
  phase's training set and on the corrective states, the largest |f| over the current phase's
  training states and the coin-left states, and the number of saturated training states.
- A non-finite tracked output at any step, or non-finite weights at a checkpoint, raises
  NonFiniteTraining naming the step and the first seeds affected. A NaN is never data.

ModelFunctions bundles what differs between model kinds; TWO_LAYER_RELU and LINEAR are the
two instances. The linear model has no hidden units, so its dead-unit counts are 0 and its
second norm column is 0.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Protocol

import torch

from gm_lab.core.runtime import DTYPE
from gm_lab.models.linear import LinearWeights, linear_outputs
from gm_lab.models.two_layer_relu import (
    TwoLayerWeights,
    two_layer_outputs,
    two_layer_preactivations,
)
from gm_lab.readouts.dead_units import count_dead_units
from gm_lab.readouts.diagnostics import count_saturated_states, largest_abs_logit, weight_norms
from gm_lab.readouts.switch_times import SignTracker
from gm_lab.training.gradients import linear_gradient, two_layer_gradient
from gm_lab.training.logistic_loss import per_seed_loss
from gm_lab.training.schedule import PhaseData

MAX_SEEDS_NAMED = 5


class NonFiniteTraining(RuntimeError):
    """Training produced a NaN or infinity."""


class WatchedStates(Protocol):
    """The states read while training (the coin line's game.WatchedStates fits this).

    coin_left (W, d): read at every checkpoint; its first n_coin_at_zero rows are also tracked
    after every step, with the probe at probe_column. corrective (C, d): the states dead units
    are counted on.
    """

    @property
    def coin_left(self) -> torch.Tensor: ...
    @property
    def probe_column(self) -> int: ...
    @property
    def n_coin_at_zero(self) -> int: ...
    @property
    def corrective(self) -> torch.Tensor: ...


@dataclass(frozen=True)
class ModelFunctions:
    outputs: Callable[[Any, torch.Tensor], torch.Tensor]
    gradient: Callable[[Any, torch.Tensor, torch.Tensor, torch.Tensor], tuple[Any, torch.Tensor]]
    step: Callable[[Any, Any, float], Any]
    norms: Callable[[Any], torch.Tensor]
    dead_units: Callable[[Any, torch.Tensor], torch.Tensor]
    tensors: Callable[[Any], tuple[torch.Tensor, ...]]


def _two_layer_step(w: TwoLayerWeights, grad: TwoLayerWeights, step_size: float) -> TwoLayerWeights:
    return TwoLayerWeights(u=w.u - step_size * grad.u, a=w.a - step_size * grad.a)


def _linear_step(w: LinearWeights, grad: LinearWeights, step_size: float) -> LinearWeights:
    return LinearWeights(w.w - step_size * grad.w)


def _linear_norms(w: LinearWeights) -> torch.Tensor:
    return torch.stack(
        [w.w.norm(dim=1), torch.zeros(w.w.shape[0], dtype=DTYPE, device=w.w.device)], dim=1
    )


TWO_LAYER_RELU = ModelFunctions(
    outputs=two_layer_outputs,
    gradient=two_layer_gradient,
    step=_two_layer_step,
    norms=weight_norms,
    dead_units=lambda w, x: count_dead_units(two_layer_preactivations(w, x)),
    tensors=lambda w: (w.u, w.a),
)

LINEAR = ModelFunctions(
    outputs=linear_outputs,
    gradient=linear_gradient,
    step=_linear_step,
    norms=_linear_norms,
    dead_units=lambda w, _x: torch.zeros(w.w.shape[0], dtype=torch.int64, device=w.w.device),
    tensors=lambda w: (w.w,),
)


@dataclass(frozen=True)
class TrainingRecord:
    """Everything recorded while training one cell. K checkpoints, P phases, S seeds,
    W coin-left states, L coin-at-0 states."""

    checkpoint_steps: torch.Tensor  # (K,) int64
    phase_end_steps: torch.Tensor  # (P,) int64
    coin_left_outputs: torch.Tensor  # (K, S, W)
    train_loss: torch.Tensor  # (K, P, S)
    weight_norms: torch.Tensor  # (K, S, 2)
    dead_on_training: torch.Tensor  # (K, P, S) int64
    dead_on_corrective: torch.Tensor  # (K, S) int64
    largest_abs_logit: torch.Tensor  # (K, S)
    saturated_states: torch.Tensor  # (K, S) int64
    first_goal_step: torch.Tensor  # (P, S, L) int64
    goal_since_step: torch.Tensor  # (P, S, L) int64
    n_strict_flips: torch.Tensor  # (P, S, L) int64
    last_strict_flip_step: torch.Tensor  # (P, S, L) int64
    largest_probe_drop: torch.Tensor  # (P, S)
    final_weights: Any


def _first_bad_seeds(bad: torch.Tensor) -> list[int]:
    return torch.nonzero(bad.flatten(1).any(dim=1)).flatten()[:MAX_SEEDS_NAMED].tolist()


def _check_finite(tensors: Sequence[torch.Tensor], step: int, what: str) -> None:
    for tensor in tensors:
        bad = ~torch.isfinite(tensor)
        if bad.any():
            seeds = _first_bad_seeds(bad.reshape(bad.shape[0], -1))
            raise NonFiniteTraining(f"non-finite {what} at step {step}, seeds {seeds}")


@dataclass
class _Recorder:
    """Fills the per-checkpoint arrays."""

    checkpoints: tuple[int, ...]
    phases: Sequence[PhaseData]
    watched: WatchedStates
    model: ModelFunctions
    arrays: dict[str, torch.Tensor]

    def record(self, step: int, w: Any, phase_index: int) -> None:
        _check_finite(self.model.tensors(w), step, "weights")
        k = self.checkpoints.index(step)
        left = self.model.outputs(w, self.watched.coin_left)
        self.arrays["coin_left_outputs"][k] = left
        self.arrays["weight_norms"][k] = self.model.norms(w)
        self.arrays["dead_on_corrective"][k] = self.model.dead_units(w, self.watched.corrective)
        for p, phase in enumerate(self.phases):
            out = self.model.outputs(w, phase.inputs)
            self.arrays["train_loss"][k, p] = per_seed_loss(out, phase.labels, phase.weights)
            self.arrays["dead_on_training"][k, p] = self.model.dead_units(w, phase.inputs)
            if p == phase_index:
                both = torch.cat([out, left], dim=1)
                self.arrays["largest_abs_logit"][k] = largest_abs_logit(both)
                margins = phase.labels * out
                self.arrays["saturated_states"][k] = count_saturated_states(margins, phase.weights)


def _empty_arrays(
    n_checkpoints: int, n_phases: int, n_seeds: int, n_left: int, device: torch.device
) -> dict[str, torch.Tensor]:
    k, p, s = n_checkpoints, n_phases, n_seeds

    def floats(*shape: int) -> torch.Tensor:
        return torch.zeros(shape, dtype=DTYPE, device=device)

    def ints(*shape: int) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.int64, device=device)

    return {
        "coin_left_outputs": floats(k, s, n_left),
        "train_loss": floats(k, p, s),
        "weight_norms": floats(k, s, 2),
        "dead_on_training": ints(k, p, s),
        "dead_on_corrective": ints(k, s),
        "largest_abs_logit": floats(k, s),
        "saturated_states": ints(k, s),
    }


def train_schedule(
    start: Any,
    phases: Sequence[PhaseData],
    step_size: float,
    checkpoints: Sequence[int],
    watched: WatchedStates,
    model: ModelFunctions,
) -> TrainingRecord:
    """Train every seed through the phases, recording checkpoints and per-step switch times."""
    checkpoint_steps = tuple(checkpoints)
    phase_ends = tuple(accumulate(p.n_steps for p in phases))
    if not phases or checkpoint_steps[0] != 0 or not set(phase_ends) <= set(checkpoint_steps):
        raise ValueError("checkpoints must start at 0 and include every phase end")
    if checkpoint_steps[-1] != phase_ends[-1]:
        raise ValueError("the last checkpoint must be the last step")
    device = watched.coin_left.device
    n_seeds = model.tensors(start)[0].shape[0]
    tracked = watched.coin_left[: watched.n_coin_at_zero]
    n_tracked = tracked.shape[0]
    n_left = watched.coin_left.shape[0]
    arrays = _empty_arrays(len(checkpoint_steps), len(phases), n_seeds, n_left, device)
    recorder = _Recorder(checkpoint_steps, phases, watched, model, arrays)
    switches = []
    w = start
    step = 0
    recorder.record(0, w, 0)
    for phase_index, phase in enumerate(phases):
        inputs = torch.cat([phase.inputs, tracked])
        zeros = torch.zeros(n_tracked, dtype=DTYPE, device=device)
        labels = torch.cat([phase.labels, zeros])
        weights = torch.cat([phase.weights, zeros])
        tracker = SignTracker(n_seeds, n_tracked, watched.probe_column, device)
        for _ in range(phase.n_steps):
            grad, outputs = model.gradient(w, inputs, labels, weights)
            seen = outputs[:, -n_tracked:]
            _check_finite([seen], step, "outputs")
            tracker.observe(step, seen)
            w = model.step(w, grad, step_size)
            step += 1
            if step in recorder.checkpoints:
                recorder.record(step, w, phase_index)
        final = model.outputs(w, tracked)
        _check_finite([final], step, "outputs")
        tracker.observe(step, final)
        switches.append(tracker.result())
    return TrainingRecord(
        checkpoint_steps=torch.tensor(checkpoint_steps, dtype=torch.int64),
        phase_end_steps=torch.tensor(phase_ends, dtype=torch.int64),
        coin_left_outputs=arrays["coin_left_outputs"],
        train_loss=arrays["train_loss"],
        weight_norms=arrays["weight_norms"],
        dead_on_training=arrays["dead_on_training"],
        dead_on_corrective=arrays["dead_on_corrective"],
        largest_abs_logit=arrays["largest_abs_logit"],
        saturated_states=arrays["saturated_states"],
        first_goal_step=torch.stack([s.first_goal_step for s in switches]),
        goal_since_step=torch.stack([s.goal_since_step for s in switches]),
        n_strict_flips=torch.stack([s.n_strict_flips for s in switches]),
        last_strict_flip_step=torch.stack([s.last_strict_flip_step for s in switches]),
        largest_probe_drop=torch.stack([s.largest_probe_drop for s in switches]),
        final_weights=w,
    )
