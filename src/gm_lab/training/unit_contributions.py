"""
Watching each unit's share of the output at one input, step by step
--------------------------------------------------------------------
MAIS #25 claims that, when every training state's label is "step right" (A8's ε = 0), no
unit's contribution a_j·relu(u_j·x*) at the probe ever decreases under a gradient step. This
helper trains two-layer networks on one phase and counts the (seed, unit, step) triples where
a contribution fell by more than tolerance·max(1, |previous contribution|).

watch_unit_contributions(start, phase, step_size, x, tolerance) -> ContributionDrops:
  n_drops — how many triples fell beyond the tolerance;
  largest_relative_drop — the largest max(0, c_before − c_after)/max(1, |c_before|) seen.
"""

from dataclasses import dataclass

import torch

from gm_lab.models.two_layer_relu import TwoLayerWeights
from gm_lab.readouts.diagnostics import unit_contributions
from gm_lab.training.gradients import two_layer_gradient
from gm_lab.training.schedule import PhaseData


@dataclass(frozen=True)
class ContributionDrops:
    n_drops: int
    largest_relative_drop: float


def watch_unit_contributions(
    start: TwoLayerWeights, phase: PhaseData, step_size: float, x: torch.Tensor, tolerance: float
) -> ContributionDrops:
    """Count per-unit contribution drops at input x over every step of the phase."""
    w = start
    before = unit_contributions(w, x)
    n_drops = 0
    largest = 0.0
    for _ in range(phase.n_steps):
        grad, _ = two_layer_gradient(w, phase.inputs, phase.labels, phase.weights)
        w = TwoLayerWeights(u=w.u - step_size * grad.u, a=w.a - step_size * grad.a)
        after = unit_contributions(w, x)
        relative = (before - after).clamp(min=0) / before.abs().clamp(min=1)
        n_drops += int((relative > tolerance).sum())
        largest = max(largest, float(relative.max()))
        before = after
    return ContributionDrops(n_drops=n_drops, largest_relative_drop=largest)
