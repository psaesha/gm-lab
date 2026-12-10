"""
Two-layer ReLU networks, many seeds at once
-------------------------------------------
MAIS-A8's network f(x) = Σ_j a_j·relu(u_j·x), with no bias and no 1/m factor
(MAIS-A8.tex:83-86, 266). Seeds are stacked on the leading axis: u is (S, m, d) and a is (S, m),
one independent network per seed. Inputs x are (N, d) rows; outputs are (S, N).

- draw_two_layer_start(run_seed, width, init_scale, n_seeds, device, cell_label=()):
  seed i draws Z (m × (d+1)) ~ N(0, 1) in float64 from its own generator, seeded with
  derive_seed(run_seed, "init", "width=m", *cell_label, "seed_index=i"); then u = σ·Z[:, :d]
  and a = σ·Z[:, d]. So a seed's start never depends on how many seeds run beside it, and two
  cells with the same width and cell_label share starts (σ only rescales them). Draws are made
  on the CPU, then moved to the device.
- two_layer_preactivations(w, inputs) -> (S, N, m): u_j·x.
- two_layer_outputs(w, inputs) -> (S, N). ReLU's slope at 0 doesn't matter here, only in the
  gradients (training/gradients.py).
- count_parameters(width) = 4·width with the (1, p, c) input.
"""

from dataclasses import dataclass
from fractions import Fraction

import torch

from gm_lab.core.runtime import DTYPE
from gm_lab.core.seeds import derive_seed, make_generator

INPUT_DIM = 3


@dataclass(frozen=True)
class TwoLayerWeights:
    """u: (S, m, d) first-layer weights; a: (S, m) output weights."""

    u: torch.Tensor
    a: torch.Tensor


def draw_two_layer_start(
    run_seed: int,
    width: int,
    init_scale: Fraction | float,
    n_seeds: int,
    device: torch.device,
    cell_label: tuple[str, ...] = (),
    input_dim: int = INPUT_DIM,
) -> TwoLayerWeights:
    """Every seed's starting weights, each from its own seeded generator, scaled by σ."""
    draws = [
        torch.randn(
            width,
            input_dim + 1,
            generator=make_generator(
                derive_seed(run_seed, "init", f"width={width}", *cell_label, f"seed_index={i}")
            ),
            dtype=DTYPE,
        )
        for i in range(n_seeds)
    ]
    z = torch.stack(draws) * float(init_scale)
    return TwoLayerWeights(
        u=z[:, :, :input_dim].contiguous().to(device), a=z[:, :, input_dim].contiguous().to(device)
    )


def two_layer_preactivations(w: TwoLayerWeights, inputs: torch.Tensor) -> torch.Tensor:
    """u_j·x for every seed, input and unit: (S, N, m)."""
    return torch.einsum("nd,smd->snm", inputs, w.u)


def two_layer_outputs(w: TwoLayerWeights, inputs: torch.Tensor) -> torch.Tensor:
    """f(x) = Σ_j a_j·relu(u_j·x) for every seed and input: (S, N)."""
    pre = two_layer_preactivations(w, inputs)
    hidden = torch.where(pre > 0, pre, torch.zeros_like(pre))
    return torch.einsum("snm,sm->sn", hidden, w.a)


def count_parameters(width: int, input_dim: int = INPUT_DIM) -> int:
    """(d + 1) parameters per unit: 4·width with the (1, p, c) input."""
    return (input_dim + 1) * width
