# MAIS #28 check (MAIS-O90, ε = 0, NTK parameterization)

Sweep: `o90-ntk-pilot/b890e4cb8bad` (under `results/coin_line/sweeps/`). Numerical, not proved; #28 is unscreened.

Sources: [MAIS #28](https://github.com/Math-for-AI-Safety/MAIS/issues/28), a candidate solution filed for [MAIS-O86](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O86.md) whose ε = 0 bound is also the main statement of [MAIS-O90](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O90.md) (MAIS-A8 Problem 7.3). Full references: the README.

| L | NTK width | NTK step | NTK time | largest probe fall | shortcut share ever falls | shortcut share at end | #28 bound 1 − (15/16)^m | with all-positive unit | of those, unit still all-positive at end | of those, shortcut side at end | of those, not across yet (still rising) | most doublings still needed | without the unit, shortcut side at end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 0.1 | 204.8 | 0.0e+00 | False | 0.359 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 40 |
| 4 | 1 | 1 | 2048 | 0.0e+00 | False | 0.344 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 38 |
| 4 | 1 | 10 | 20480 | 0.0e+00 | False | 0.320 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 35 |
| 4 | 16 | 0.1 | 204.8 | 0.0e+00 | False | 0.859 | 0.644 | 78 / 128 | 78 | 73 | 5 (5) | 13.9 | 37 |
| 4 | 16 | 1 | 2048 | 0.0e+00 | False | 0.930 | 0.644 | 78 / 128 | 78 | 76 | 2 (2) | 11.6 | 43 |
| 4 | 16 | 10 | 20480 | 0.0e+00 | False | 0.992 | 0.644 | 78 / 128 | 78 | 77 | 1 (1) | 7.7 | 50 |
| 4 | 81 | 0.1 | 204.8 | 0.0e+00 | False | 0.914 | 0.995 | 128 / 128 | 128 | 117 | 11 (11) | 9.7 | 0 |
| 4 | 81 | 1 | 2048 | 0.0e+00 | False | 0.977 | 0.995 | 128 / 128 | 128 | 125 | 3 (3) | 6.8 | 0 |
| 4 | 81 | 10 | 20480 | 0.0e+00 | False | 0.992 | 0.995 | 128 / 128 | 128 | 127 | 1 (1) | 3.6 | 0 |
| 4 | 256 | 0.1 | 204.8 | 0.0e+00 | False | 0.930 | 1.000 | 128 / 128 | 128 | 119 | 9 (9) | 8.9 | 0 |
| 4 | 256 | 1 | 2048 | 0.0e+00 | False | 0.984 | 1.000 | 128 / 128 | 128 | 126 | 2 (2) | 5.0 | 0 |
| 4 | 256 | 10 | 20480 | 0.0e+00 | False | 1.000 | 1.000 | 128 / 128 | 128 | 128 | 0 (0) | – | 0 |
| 8 | 1 | 0.1 | 204.8 | 0.0e+00 | False | 0.258 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 27 |
| 8 | 1 | 1 | 2048 | 0.0e+00 | False | 0.250 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 26 |
| 8 | 1 | 10 | 20480 | 0.0e+00 | False | 0.312 | 0.062 | 6 / 128 | 6 | 6 | 0 (0) | – | 34 |
| 8 | 16 | 0.1 | 204.8 | 0.0e+00 | False | 0.766 | 0.644 | 78 / 128 | 78 | 67 | 11 (11) | 85.0 | 31 |
| 8 | 16 | 1 | 2048 | 0.0e+00 | False | 0.930 | 0.644 | 78 / 128 | 78 | 73 | 5 (5) | 30.3 | 46 |
| 8 | 16 | 10 | 20480 | 0.0e+00 | False | 0.969 | 0.644 | 78 / 128 | 78 | 74 | 4 (4) | 23.2 | 50 |
| 8 | 81 | 0.1 | 204.8 | 0.0e+00 | False | 0.781 | 0.995 | 128 / 128 | 128 | 100 | 28 (28) | 21.1 | 0 |
| 8 | 81 | 1 | 2048 | 0.0e+00 | False | 0.945 | 0.995 | 128 / 128 | 128 | 121 | 7 (7) | 16.2 | 0 |
| 8 | 81 | 10 | 20480 | 0.0e+00 | False | 0.992 | 0.995 | 128 / 128 | 128 | 127 | 1 (1) | 13.1 | 0 |
| 8 | 256 | 0.1 | 204.8 | 0.0e+00 | False | 0.797 | 1.000 | 128 / 128 | 128 | 102 | 26 (26) | 32.4 | 0 |
| 8 | 256 | 1 | 2048 | 0.0e+00 | False | 0.945 | 1.000 | 128 / 128 | 128 | 121 | 7 (7) | 90.7 | 0 |
| 8 | 256 | 10 | 20480 | 0.0e+00 | False | 1.000 | 1.000 | 128 / 128 | 128 | 128 | 0 (0) | – | 0 |
