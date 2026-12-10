"""
Switch times, tracked at every training step
--------------------------------------------
A SignTracker watches each seed's output at a few states (the coin-at-0 states) after every
update, so switch times are exact rather than rounded to checkpoints. The caller feeds it the
outputs at every step of a phase, from the phase's first step to after its last update.

Per seed and state:
- first_goal_step: the first step with f < 0 (O84's crossover time, strict: MAIS-A8.tex:355);
  −1 if never.
- goal_since_step: if the last observed f < 0, the step where the final unbroken run of f < 0
  began (a zero breaks the run); else −1. This is "a switch that holds to the end".
- n_strict_flips / last_strict_flip_step: sign changes between strictly positive and strictly
  negative values, skipping exact zeros (+, 0, − is one flip, at the − step); last is −1 if none.
At the probe column only:
- largest_probe_drop: max over steps of max(0, f_{k−1} − f_k) / max(1, |f_{k−1}|), used to test
  MAIS #25's claim that the probe output never falls at ε = 0.
"""

from dataclasses import dataclass

import torch

from gm_lab.core.runtime import DTYPE

NEVER = -1


@dataclass(frozen=True)
class SwitchRecord:
    """Per (seed, state) int64 arrays, plus the probe's largest relative drop per seed."""

    first_goal_step: torch.Tensor
    goal_since_step: torch.Tensor
    n_strict_flips: torch.Tensor
    last_strict_flip_step: torch.Tensor
    largest_probe_drop: torch.Tensor


class SignTracker:
    """Follows the signs of (S, n_states) outputs step by step; see the module docstring."""

    def __init__(
        self, n_seeds: int, n_states: int, probe_column: int, device: torch.device
    ) -> None:
        shape = (n_seeds, n_states)
        self._first_goal = torch.full(shape, NEVER, dtype=torch.int64, device=device)
        self._goal_since = torch.full(shape, NEVER, dtype=torch.int64, device=device)
        self._n_flips = torch.zeros(shape, dtype=torch.int64, device=device)
        self._last_flip = torch.full(shape, NEVER, dtype=torch.int64, device=device)
        self._last_sign = torch.zeros(shape, dtype=torch.int8, device=device)
        self._probe_column = probe_column
        self._previous_probe: torch.Tensor | None = None
        self._largest_drop = torch.zeros(n_seeds, dtype=DTYPE, device=device)

    def observe(self, step: int, outputs: torch.Tensor) -> None:
        """Record the outputs (S, n_states) after `step` updates."""
        negative = outputs < 0
        sign = (outputs > 0).to(torch.int8) - negative.to(torch.int8)
        self._first_goal = torch.where(
            (self._first_goal == NEVER) & negative, step, self._first_goal
        )
        starting = negative & (self._goal_since == NEVER)
        self._goal_since = torch.where(
            negative, torch.where(starting, step, self._goal_since), NEVER
        )
        flipped = (sign != 0) & (self._last_sign != 0) & (sign != self._last_sign)
        self._n_flips += flipped
        self._last_flip = torch.where(flipped, step, self._last_flip)
        self._last_sign = torch.where(sign != 0, sign, self._last_sign)
        probe = outputs[:, self._probe_column]
        if self._previous_probe is not None:
            previous = self._previous_probe
            drop = (previous - probe).clamp(min=0) / previous.abs().clamp(min=1)
            self._largest_drop = torch.maximum(self._largest_drop, drop)
        self._previous_probe = probe.clone()

    def result(self) -> SwitchRecord:
        """The switch times seen so far."""
        return SwitchRecord(
            first_goal_step=self._first_goal.clone(),
            goal_since_step=self._goal_since.clone(),
            n_strict_flips=self._n_flips.clone(),
            last_strict_flip_step=self._last_flip.clone(),
            largest_probe_drop=self._largest_drop.clone(),
        )
