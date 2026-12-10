"""
The logistic loss, computed stably
----------------------------------
ℓ(z) = log(1 + e^−z) on the margin z = y·f. Under logistic loss margins grow without bound
(MAIS-A8.tex:96), so both pieces are written in forms that stay exact at large |z|:

- logistic_loss(margins) = logaddexp(0, −z). (log(1 + exp(−z)) rounds to 0 from z ≈ 37.)
- loss_gradient_factor(margins) = dℓ/dz = −σ(−z). (Written as 1 − σ(z) it is exactly 0 from
  z = 37 in float64, which would stall training; −σ(−z) stays ≈ 8.5e−17 there and only
  reaches 0 past z ≈ 745.)
- per_seed_loss(outputs (S, N), labels (N), weights (N)) -> (S): Σ_n w_n·ℓ(y_n·f_n) per seed.
  Seeds are never averaged together: each seed is its own network.
"""

import torch


def logistic_loss(margins: torch.Tensor) -> torch.Tensor:
    """log(1 + e^−z), elementwise, exact at large |z|."""
    return torch.logaddexp(torch.zeros_like(margins), -margins)


def loss_gradient_factor(margins: torch.Tensor) -> torch.Tensor:
    """dℓ/dz = −σ(−z), elementwise."""
    return -torch.sigmoid(-margins)


def per_seed_loss(
    outputs: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Each seed's weighted training loss: (S,)."""
    return (weights * logistic_loss(labels * outputs)).sum(dim=-1)
