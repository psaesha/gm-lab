<!--
Draft, for the user to post as a comment on MAIS #19 ("MAIS-O91: finite-step numerical atlas").
Not posted. Check the credit line before posting. Source numbers: reports/kernel-quantities/.
-->

**Independent check of the Gaussian conditional estimates (numerical)**

The issue asks for review of the normalization of the Gaussian conditional probabilities. We recomputed $Q(L)$ from its definition in MAIS-A8 Question 5.10, with no code from this thread, and get the same numbers.

Here $Q(L)$ is the probability that $g(x^*) > 0$ given $g > 0$ at every training input $(1, p, L)$ with $0 \le p \le L-1$, where $g$ is the Gaussian process with the arc-cosine kernel $K$ of Question 5.10 and $x^* = (1, \lceil L/2\rceil, 0)$ is the probe. We computed it two ways:

1. as the ratio of two orthant probabilities, $P(g > 0$ on the $L$ training inputs and the probe$)$ divided by $P(g > 0$ on the $L$ training inputs$)$, each by Genz's numerical integration (SciPy's `multivariate_normal.cdf`, absolute and relative tolerance $10^{-9}$, at most $10^7$ points);
2. by 40 million direct draws of the Gaussian vector, counting the draws positive on all training inputs and, among those, the draws positive at the probe.

| $L$ | Genz ratio | 40M direct draws (± 1 SE) | #19 |
|---|---|---|---|
| 4 | 0.7230454 | 0.72310 ± 0.00011 | 0.7230466 |
| 8 | 0.7293433 | 0.72927 ± 0.00011 | 0.7293445 |
| 16 | 0.7349169 | 0.73475 ± 0.00011 | 0.7349167 |

The Genz values agree with #19's to within $1.2 \times 10^{-6}$. That is as close as the method can confirm, since two Genz runs with different random lattices differ by up to $7 \times 10^{-6}$. The sampled values are within 1.5 standard errors of the Genz values. So the normalization in #19 is the conditional one the question defines.

Status: numerical, not proved. Computed by [your name] with Claude (Anthropic) as AI coauthor (code and computation). Code available on request. Offered under the repository's CC BY 4.0 terms.
