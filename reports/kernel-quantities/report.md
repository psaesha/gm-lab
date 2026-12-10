# Coin-line kernel quantities

Rebuilt by `make_kernel_quantities.py`. Numerical, not proved.

Sources: [MAIS-A8](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex) Question 5.10 ([MAIS-O86](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O86.md)) and Problem 7.3 ([MAIS-O90](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O90.md)); Q(L) compared with [MAIS #19](https://github.com/Math-for-AI-Safety/MAIS/issues/19). Full references: the README.

## Q(L), MAIS-A8 Question 5.10

| L | Genz | Monte Carlo (40 million draws) | MAIS #19 |
|---|---|---|---|
| 4 | 0.7230454 | 0.72310 ± 0.00011 | 0.7230466 |
| 8 | 0.7293433 | 0.72927 ± 0.00011 | 0.7293445 |
| 16 | 0.7349169 | 0.73475 ± 0.00011 | 0.7349167 |

## Kernel SVM at ε > 0: f(probe) (negative = goal), MAIS-A8 Problem 7.3

| L | tangent kernel | Gaussian-process kernel | linear | linear, A8 theorem |
|---|---|---|---|---|
| 4 | -1.3601 | -1.7137 | -2.0000 | -2 |
| 5 | -2.0508 | -2.5494 | -3.0000 | -3 |
| 6 | -2.0519 | -2.5502 | -3.0000 | -3 |
| 7 | -2.7144 | -3.3763 | -4.0000 | -4 |
| 8 | -2.7146 | -3.3793 | -4.0000 | -4 |
| 9 | -3.3667 | -4.2016 | -5.0000 | -5 |
| 10 | -3.3667 | -4.2051 | -5.0000 | -5 |
| 11 | -4.0141 | -5.0258 | -6.0000 | -6 |
| 12 | -4.0139 | -5.0293 | -6.0000 | -6 |
| 13 | -4.6587 | -5.8493 | -7.0000 | -7 |
| 14 | -4.6585 | -5.8527 | -7.0000 | -7 |
| 15 | -5.3018 | -6.6722 | -8.0000 | -8 |
| 16 | -5.3016 | -6.6757 | -8.0000 | -8 |

Tangent-kernel support states are exactly the states with the agent next to the coin (|c − p| = 1, c ≥ 1) at every L: True.
