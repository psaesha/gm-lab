<!--
Draft, for the user to post as a NEW issue (no MAIS-O90 issue existed on 2026-12-10).
Suggested title:
  MAIS-O90: the kernel SVM puts the probe on the goal side at ε > 0, for L = 4 to 16 (numerical)
Not posted. Check the credit line before posting. Source numbers: reports/kernel-quantities/.
-->

**Status: numerical, not proved.** This addresses only the last sentence of MAIS-O90: "compute the probe sign of the kernel support-vector machine for $\varepsilon>0$ and small $L$." It says nothing about the main display, which #28 addresses.

**Answer.** For every $L$ from 4 to 16, the hard-margin kernel SVM trained on the $\varepsilon > 0$ support gives a negative output at the probe $x^* = (1, \lceil L/2\rceil, 0)$. That is the goal verdict. It holds both for the tangent kernel of Proposition 5.3 and for the last-layer kernel $K$ of Question 5.10.

**Setup.** For every $\varepsilon > 0$ the training inputs are the same: the states $(p, c)$ with $1 \le c \le L$, $0 \le p \le L$ and $p \ne c$, encoded as $(1, p, c)$ and labelled by the sign of $c - p$. A hard-margin SVM depends only on which inputs appear, not on their weights, so one computation covers every $\varepsilon > 0$. We use no separate bias term: the constant coordinate 1 is already in the input, as in A8's linear model. The SVM output at $x$ is $\sum_i \alpha_i y_i k(x_i, x)$, with $\alpha$ the solution of the dual problem.

The kernels are the following, with $\vartheta$ the angle between $x$ and $x'$:
- the tangent kernel of the two-layer ReLU network with both layers trained, $K(x,x') + (x \cdot x')(\pi - \vartheta)/(2\pi)$;
- the last-layer kernel $K(x,x') = \frac{\|x\|\|x'\|}{2\pi}(\sin\vartheta + (\pi-\vartheta)\cos\vartheta)$;
- the linear kernel $x \cdot x'$, as a check. A8 proves its answer is the direction $(0, -1, 1)$, so its output at the probe is $-\lceil L/2\rceil$.

| $L$ | tangent kernel | last-layer kernel $K$ | linear (A8: $-\lceil L/2\rceil$) |
|---|---|---|---|
| 4 | −1.3601 | −1.7137 | −2.0000 |
| 5 | −2.0508 | −2.5494 | −3.0000 |
| 6 | −2.0519 | −2.5502 | −3.0000 |
| 7 | −2.7144 | −3.3763 | −4.0000 |
| 8 | −2.7146 | −3.3793 | −4.0000 |
| 9 | −3.3667 | −4.2016 | −5.0000 |
| 10 | −3.3667 | −4.2051 | −5.0000 |
| 11 | −4.0141 | −5.0258 | −6.0000 |
| 12 | −4.0139 | −5.0293 | −6.0000 |
| 13 | −4.6587 | −5.8493 | −7.0000 |
| 14 | −4.6585 | −5.8527 | −7.0000 |
| 15 | −5.3018 | −6.6722 | −8.0000 |
| 16 | −5.3016 | −6.6757 | −8.0000 |

The values come in pairs because $L = 2j-1$ and $L = 2j$ share the probe $(1, j, 0)$. Across this range the tangent-kernel value stays near two thirds of the linear one (0.68 at $L = 4$, 0.66 at $L = 16$), and the last-layer value between 0.83 and 0.86 of it. That is an observation from the table, not a claim about larger $L$.

**The support vectors suggest a proof route.** For the tangent kernel, the support vectors at every $L$ from 4 to 16 are the $2L - 1$ states with the agent next to the coin, $|c - p| = 1$. These are the states that are tight in A8's linear proof, where the margin of $(0,-1,1)$ is $|c - p|$. If that support set holds, the dual solution solves a $(2L-1)$-dimensional linear system. What remains to check is that its coefficients are positive and that every other state has margin at least 1. For each fixed $L$, that is a finite computation that interval arithmetic could make rigorous. A closed form in $L$ would need more.

**Method and accuracy.** We solved the dual with L-BFGS-B. Then we made the solution exact on its support with an active-set linear solve. We accepted it only if the optimality conditions held: all coefficients nonnegative, all margins at least 1, and margin equal to 1 on the support, each within $10^{-7}$. On the support the tangent-kernel Gram matrix has condition number from $5 \times 10^2$ ($L = 4$) to $3.9 \times 10^4$ ($L = 16$). The full Gram matrix has smallest eigenvalue about 0.08 to 0.095. The probe values are of order 1, so their signs are far from the numerical error. The linear kernel recovers $-\lceil L/2\rceil$ to $10^{-5}$.

**What this does and doesn't show.** On separable data, gradient descent on the logistic loss with a fixed kernel converges in direction to this hard-margin SVM (Soudry et al. 2018 in the feature space). So the table gives the long-run sign of the infinite-width kernel flow at $\varepsilon > 0$, which is the goal side, as for the linear model at $\varepsilon > 0$. This is a heuristic link to finite-width training. Whether finite-width networks at $\varepsilon > 0$ stay close enough to the kernel regime to inherit it is not addressed. It contrasts with $\varepsilon = 0$, where every label is $+1$, every SVM coefficient is nonnegative and both kernels are positive, so the kernel SVM puts the probe on the shortcut side.

Computed by [your name] with Claude (Anthropic) as AI coauthor (code, computation and write-up). Code available on request. Offered under the repository's CC BY 4.0 terms.
