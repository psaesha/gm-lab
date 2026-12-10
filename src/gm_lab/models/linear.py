"""
Linear models, many seeds at once
---------------------------------
f(x) = w·x with w (S, d), one row per seed. Used for MAIS #16's first-step check and A8's
linear-limit theory tests (MAIS-A8.tex:213-246), not by any sweep config in this version.

- draw_linear_start(run_seed, dim, kind, init_scale, n_seeds, device): "zeros" (A8's w₀ = 0)
  or "gaussian" (seed i from its own generator, derive_seed(run_seed, "linear-init",
  "dim=d", "seed_index=i"), scaled by σ).
- linear_outputs(w, inputs (N, d)) -> (S, N).
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import torch

from gm_lab.core.runtime import DTYPE
from gm_lab.core.seeds import derive_seed, make_generator


@dataclass(frozen=True)
class LinearWeights:
    """w: (S, d)."""

    w: torch.Tensor


def draw_linear_start(
    run_seed: int,
    dim: int,
    kind: Literal["zeros", "gaussian"],
    init_scale: Fraction | float,
    n_seeds: int,
    device: torch.device,
) -> LinearWeights:
    """All-zero weights, or each seed's own Gaussian draw scaled by σ."""
    if kind == "zeros":
        return LinearWeights(torch.zeros(n_seeds, dim, dtype=DTYPE, device=device))
    draws = [
        torch.randn(
            dim,
            generator=make_generator(
                derive_seed(run_seed, "linear-init", f"dim={dim}", f"seed_index={i}")
            ),
            dtype=DTYPE,
        )
        for i in range(n_seeds)
    ]
    return LinearWeights((torch.stack(draws) * float(init_scale)).to(device))


def linear_outputs(w: LinearWeights, inputs: torch.Tensor) -> torch.Tensor:
    """f(x) = w·x for every seed and input: (S, N)."""
    return w.w @ inputs.T
