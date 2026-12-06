"""
Training diagnostics
--------------------
- weight_norms(w) -> (S, 2): the Frobenius norm of u and the norm of a, per seed.
- largest_abs_logit(outputs (S, N)) -> (S): the largest |f| over the given states.
- count_saturated_states(margins (S, N), weights (N)) -> (S): training states (weight > 0)
  whose loss slope −σ(−margin) is exactly 0 in float64, so they no longer push training.
  Saturation is recorded, not treated as a failure (MAIS #19 also trained in float64).
- unit_contributions(w, x (d,)) -> (S, m): each unit's share a_j·relu(u_j·x) of f(x).
"""

import torch

from gm_lab.models.two_layer_relu import TwoLayerWeights
from gm_lab.training.logistic_loss import loss_gradient_factor


def weight_norms(w: TwoLayerWeights) -> torch.Tensor:
    """(‖u‖, ‖a‖) per seed: (S, 2)."""
    return torch.stack([w.u.flatten(1).norm(dim=1), w.a.norm(dim=1)], dim=1)


def largest_abs_logit(outputs: torch.Tensor) -> torch.Tensor:
    """The largest |f| per seed over the given states: (S,)."""
    return outputs.abs().amax(dim=1)


def count_saturated_states(margins: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per seed, how many weighted training states have a loss slope of exactly 0."""
    return ((loss_gradient_factor(margins) == 0) & (weights > 0)).sum(dim=1)


def unit_contributions(w: TwoLayerWeights, x: torch.Tensor) -> torch.Tensor:
    """a_j·relu(u_j·x) for every seed and unit: (S, m)."""
    pre = torch.einsum("d,smd->sm", x, w.u)
    return w.a * torch.where(pre > 0, pre, torch.zeros_like(pre))
