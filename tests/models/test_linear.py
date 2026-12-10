"""Layer 2: linear models batched over seeds."""

import torch

from gm_lab.models.linear import LinearWeights, draw_linear_start, linear_outputs

CPU = torch.device("cpu")


def test_the_zero_start_is_all_zeros() -> None:
    w = draw_linear_start(1, 3, "zeros", 1, 4, CPU)
    assert w.w.shape == (4, 3) and torch.count_nonzero(w.w) == 0


def test_gaussian_starts_are_seeded_and_scaled() -> None:
    one = draw_linear_start(1, 3, "gaussian", 1, 8, CPU)
    again = draw_linear_start(1, 3, "gaussian", 2, 16, CPU)
    assert torch.equal(again.w[:8], 2 * one.w)


def test_outputs_are_w_dot_x() -> None:
    w = LinearWeights(torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 1.0]], dtype=torch.float64))
    x = torch.tensor([[1.0, 2.0, 0.0], [1.0, 0.0, 4.0]], dtype=torch.float64)
    assert linear_outputs(w, x).tolist() == [[5.0, 13.0], [-2.0, 4.0]]
