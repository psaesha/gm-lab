"""
Training phases and checkpoints
-------------------------------
- PhaseData: one phase of training — the exact training set (inputs (N, 3), labels (N),
  weights (N)) and how many full-batch steps to take on it. A run is a sequence of phases;
  steps are numbered globally across them.
- doubling_checkpoints(total_steps, phase_ends): the steps whose weights are recorded:
  0, 1, 2, 4, 8, ... up to total_steps, plus every phase end. Checkpoint k holds the weights
  after exactly k updates. 1,024 steps give 12 checkpoints; 16,384 give 16.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhaseData:
    inputs: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    n_steps: int


def doubling_checkpoints(total_steps: int, phase_ends: tuple[int, ...] = ()) -> tuple[int, ...]:
    """0 and every power of two up to total_steps, plus total_steps and every phase end."""
    if total_steps < 0:
        raise ValueError("total_steps must be non-negative")
    steps = {0, total_steps, *phase_ends}
    power = 1
    while power <= total_steps:
        steps.add(power)
        power *= 2
    return tuple(sorted(s for s in steps if 0 <= s <= total_steps))
