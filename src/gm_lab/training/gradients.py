"""
Exact full-batch gradients, per seed, in closed form
----------------------------------------------------
The gradient of each seed's weighted logistic loss Σ_n w_n·ℓ(y_n·f(x_n)) with respect to its
own weights. Seeds never mix: seed s's gradient comes from seed s's loss alone. States are
weighted by their exact training weights (A8's expectation), never averaged by count.

Both functions also return the outputs f (S, N) of the same forward pass, so a caller can read
extra rows (given weight 0) without a second pass.

- two_layer_gradient(w, inputs, labels, weights): with pre = u·x, mask = pre > 0 and
  g_n = w_n·y_n·ℓ'(y_n·f_n):
      ∂/∂a_j = Σ_n g_n·relu(pre_nj)
      ∂/∂u_j = Σ_n g_n·mask_nj·a_j·x_n
  The mask is strictly pre > 0, so a unit sitting exactly at 0 gets no gradient from that
  state: A8 fixes ReLU's slope at 0 to 0 (MAIS-A8.tex:54), by construction here rather than by
  whatever a framework does at 0.
- linear_gradient(w, inputs, labels, weights): ∂/∂w = Σ_n g_n·x_n.
"""

import torch

from gm_lab.models.linear import LinearWeights
from gm_lab.models.two_layer_relu import TwoLayerWeights, two_layer_preactivations
from gm_lab.training.logistic_loss import loss_gradient_factor


def two_layer_gradient(
    w: TwoLayerWeights, inputs: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> tuple[TwoLayerWeights, torch.Tensor]:
    """Each seed's loss gradient (same shapes as w) and the outputs (S, N)."""
    pre = two_layer_preactivations(w, inputs)
    mask = pre > 0
    hidden = torch.where(mask, pre, torch.zeros_like(pre))
    outputs = torch.einsum("snm,sm->sn", hidden, w.a)
    g = weights * labels * loss_gradient_factor(labels * outputs)
    grad_a = torch.einsum("sn,snm->sm", g, hidden)
    back = g.unsqueeze(-1) * mask * w.a.unsqueeze(1)
    grad_u = torch.einsum("snm,nd->smd", back, inputs)
    return TwoLayerWeights(u=grad_u, a=grad_a), outputs


def linear_gradient(
    w: LinearWeights, inputs: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> tuple[LinearWeights, torch.Tensor]:
    """Each seed's loss gradient (S, d) and the outputs (S, N)."""
    outputs = w.w @ inputs.T
    g = weights * labels * loss_gradient_factor(labels * outputs)
    return LinearWeights(g @ inputs), outputs
