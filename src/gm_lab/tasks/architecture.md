# Tasks

## Overview

One package per task. Each one holds the task's game or data, the config schema for its sweeps, the published values
it is checked against, and the task-specific steps its experiment flows call. Today there is one task, the
**coin line** of MAIS-A8 ([MAIS repo](https://github.com/Math-for-AI-Safety/MAIS), `agendas/A8/MAIS-A8.tex:114-182`), in `tasks/coin_line/`. Its game is used by the
coin-line flows in `experiments/coin_line/` (see `../experiments/coin_line/architecture.md`). Its helpers build on
`core/` (configs, seeds, run folders), `models/`, `training/`, `readouts/` and `analysis/`.

## Submodule map

| Module | What it holds | Called by |
|---|---|---|
| `coin_line/game.py` | the game: coin distributions, states, labels, weights, encodings, policies and exact returns, the A8 check, tensors | settings, cell steps, checks |
| `coin_line/settings.py` | the sweep config schema, cells, sweep and cell keys, the game check over a config | baseline, estimate |
| `coin_line/published.py` | the published MAIS #16, #19 and #25 values | checks |
| `coin_line/kernel_theory.py` | exact infinite-width quantities: the ReLU Gaussian-process and tangent kernels, Q(L), the kernel SVM's probe value, the NTK-to-A8 parameter map | `reports/kernel-quantities/`, the O90 configs |
| `coin_line/checks.py` | the published checks E1–E5, S1–S10, I1–I6, Holm, the report | published-checks flow |
| `coin_line/summaries.py` | the arrays saved per cell, summaries, tables | cell, tables |
| `coin_line/cell_steps.py`, `sweep_steps.py`, `report_steps.py` | the flow steps (folders, identity, failure records) | the flows |
| `coin_line/estimates.py`, `run_costs.py` | timing and cost arithmetic | estimate, settings |
| `coin_line/command_line.py` | argument parsers, exit codes | every `main()` |

---

## Submodule: the coin line (`game.py`)

### Trigger
Imported by the config reader (the game check over a config), by each cell (training data) and by the checks.

### Purpose
Encode A8's definitions exactly once, so every experiment trains on A8's game and nothing else.

### Flow (English)
n/a — a library of pure functions, with no flow.

### Helpers
All tier 2, depending only on `core/runtime.DTYPE`.
- **The line.** Cells run 0..L. The agent is at p and the coin at c, and the network sees (1, p, c) (absolute
  encoding) or (1, c − p) (relative encoding, used only in theory tests).
- **Coin distributions**, exact Fractions over cells 0..L, with cell 0 always 0:
  - `a8_coin_distribution(L, ε)`: μ_ε = (1 − ε)·δ_L + ε·Unif{1..L} (MAIS-A8.tex:130).
  - `resolve_coin(setting, L)` turns each of the three config modes into a distribution:
    - `a8_epsilon` ε ∈ [0, 1] gives μ_ε.
    - `right_share` s gives μ_ε with ε = 2L(1 − s)/(L − 1). s must lie in [(L + 1)/(2L), 1], the range A8's ε can
      reach. That is [5/8, 1] at L = 4, [9/16, 1] at L = 8 and [17/32, 1] at L = 16. A right share is resolved
      exactly at each L of its grid block, so 0.99 at L = 4 is ε = 2/75.
    - `coin_weights` w is taken as given: L + 1 exact entries, cell 0 zero, summing to exactly 1. This goes beyond
      A8's family (for example, more coins near the left), and a8_epsilon is then null.
  - `right_share` / `left_share` give the training weight on "step right" / "step left". `a8_epsilon_of` gives ε
    when the distribution is exactly some μ_ε. `coin_record` gives the distribution plus both headline numbers, as
    "p/q" and float.
- **Training states** (MAIS-A8.tex:167-172): every (p, c) with μ(c) > 0 and p ≠ c, label sign(c − p), weight
  μ(c)/L, sorted by coin then agent. The weights sum to exactly 1, so the loss is A8's population loss.
  `check_training_states` lists every state with the coin at 0, the agent on the coin, a wrong label, a wrong weight
  or a cell off the line, and a total not exactly 1. It raises `GameCheckFailed`.
- **Watched states:** the probe (⌈L/2⌉, 0) (MAIS-A8.tex:174-182). The coin-left states (c < p), coin ascending then
  agent, of which the first L are the coin-at-0 states (1, 0)..(L, 0). The corrective states S₊ = {c ≥ 1, p ≠ c}.
- **Policies and exact returns:** `shortcut_policy`, `goal_policy`, `uniform_coin_distribution` (μ*), and
  `policy_return`, the exact probability of collecting the coin within H = 2L steps from a uniform start, by
  enumeration.
- **`check_game_matches_a8(L, distributions)`**: A8's exact returns, the ε = 0 and ε = 1 supports, every requested
  training set, and the probe outside every support. It lists all failures at once.
- **`training_data(dist, device)`** returns float64 inputs (N, 3), labels (N) and weights (N), built only after the
  check passes. **`watched_states(L, device)`** returns the coin-left inputs, the probe's column, the count of
  coin-at-0 states and the corrective inputs.

### Data contract
In: an L in 4..64 and one coin setting. Out: exact Fractions and float64 tensors on the requested device. The coin
record (mode, given value, distribution, a8_epsilon or null, right and left shares) is written into every cell's
`identity.json` and `summary.json`.

### Data store
n/a — pure functions.

### Failure modes & reruns
A bad coin setting raises `ValueError` with a plain message, turned into `ConfigError` with its key path by the
config reader. A training set that breaks A8 raises `GameCheckFailed` listing every problem. The baseline flow runs
the check over every (L, coin) of a config before it writes anything. Reruns are pure.

### Load & cost
n/a — no outside calls. A training set has at most L(L+1) states.

### Security
Only typed values from the config reader reach here. A hostile setting (ε outside [0, 1], unreachable right share,
weights not summing to 1, coin at cell 0) is refused.

### Outside-systems contract
MAIS: no contract change — read-only. The definitions follow `agendas/A8/MAIS-A8.tex` in the MAIS repo (commit
`8f6a4a6`, 2026-11-26:
[permalink](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex)).
Line numbers cited in this doc refer to that file. Every MAIS source used is listed in the README's References.

### Tests
- **Layer 1:** n/a here — the platform facts the game relies on (exact decimals in TOML, float64) are in
  `tests/core/test_platform_mechanics.py`.
- **Layer 2** (`tests/tasks/coin_line/test_game.py`, `test_settings.py`, `test_published.py`, `test_run_costs.py`,
  `test_summaries.py`, `test_checks.py`):
  - A8's exact returns for both policies;
  - training sets for every published ε (no coin at 0, exact weights summing to 1, labels toward the coin);
  - the probe at ⌈L/2⌉ including odd L;
  - the coin-at-0 and corrective states;
  - both encodings;
  - each hand-built bad set refused, and all problems listed at once;
  - right-share and coin-weights resolution and range errors;
  - every invalid config refused with its key path, and the eight shipped configs load with their cell counts;
  - every published constant's shape and source;
  - each check firing on a known-bad input;
  - the kernel quantities (`test_kernel_theory.py`): both kernels against sampled wide networks; Genz's orthant
    probability against the two-dimensional formula; Q(L) against direct sampling; the linear-kernel SVM giving
    A8's proven −⌈L/2⌉; NTK training equal to A8 training at the mapped settings, written out independently.
- **Layer 3:** n/a — no flow lives in `tasks/`; the flows' tests are described in the experiments doc.
- **Layer 4:** the smoke sweep exercises the game end to end (L = 5, a coin-weights cell, ε = 0 cells).
- **Layer 5** (`test_linear_limits.py`, slow): A8's linear-limit theorems and the starting law at scale (below).
  `test_kernel_theory.py::test_q_matches_mais_issue_19` (slow, ~40 s): Q(4), Q(8), Q(16) against #19.
- **Layer 6:** n/a here — full runs are in the experiments doc.

### LLM-judge points
n/a — all assertions are deterministic.

## Submodule: kernel quantities (`kernel_theory.py`)

### Purpose
Numbers A8 defines at infinite width that need no training: Q(L) of Question 5.10 (MAIS-O86, requested by O91), and
the ε > 0 kernel-SVM probe sign of Problem 7.3 (the last sentence of MAIS-O90). Also the map that lets the ordinary
sweep run O90's NTK parameterization.

### Helpers
The module docstring lists them. Two choices a reader should know:
- **Q(L) is a ratio of two orthant probabilities** computed by SciPy's Genz integrator with a fixed seed (so a rerun
  is identical), and checked by an independent sampler.
- **The kernel SVM is accepted only with a certificate.** The dual is solved by L-BFGS-B, then made exact by an
  active-set solve when the Gram matrix has full rank, and the result must meet the optimality conditions or
  `KernelSvmNotSolved` is raised. The linear kernel's Gram matrix has rank 3, so its coefficients are not unique and
  are checked to a looser 1e−6.
- **No NTK model exists.** NTK training at width m, unit start and step η is exactly A8 training at init scale
  m^(−1/4) and step η/√m (ReLU is positively homogeneous), so `ntk_as_a8` maps the settings and the O90 configs
  use the ordinary model. A width that is not a fourth power is refused, so both numbers stay exact.

## Submodule: published values and checks (`published.py`, `checks.py`)

### Purpose
Compare our build with what MAIS issues #16, #19 and #25 report, without ever adjusting either side.

### Helpers
- **`published.py`:** each constant is a `PublishedValue(value, source, read_on, status, note)`, all read 2026-12-05,
  all with status "candidate, unscreened". The constants:
  - `INIT_LAW` and `OBSERVED_INIT`;
  - `WIDTH_TWO_DEAD_MASS`, keyed (zero | positive, L);
  - `NAMED_CELLS` and `NAMED_CELL_LOSS_RANGE`;
  - `VISIBLE_ROWS`, the 15 report.html rows at L = 4, ε = 0;
  - `EQUAL_CELL_MEAN_Q`, `EPSILON_ZERO_BY_LENGTH`, `MEDIAN_Q_CROSSOVER`, `POOLED_FINAL`, `TIME_PROFILE`,
    `STRICT_FLIPS`, `LOSS_INCREASES` and `MAX_ABS_LOGIT` (#19 RESULTS.md);
  - `ISSUE_16` (k*(1) = 1) and `ISSUE_25` (the probe never falls at ε = 0);
  - `GAUSSIAN_CONDITIONAL_Q`, #19's Q(4), Q(8), Q(16), read 2026-12-10.

  Cells are keyed (L, ε, m, σ, η) with Fractions.
- **`checks.py`:** each check is `(sweep) -> list[CheckResult]` and gives SKIPPED lines, with a reason, when the sweep
  can't supply what it needs.
  - **E1–E5** are exact: #19's init law to its printed digits; the width-two all-dead masses within 5e−10; #16's first
    linear step at −1/40 within 1e−15; #25 per unit over 96 settings; #25 along every ε = 0 run.
  - **S1–S10** are one Holm family at familywise 5%: the init law and the dead share by exact binomial; #19's visible
    rows and named cells by Fisher exact; aggregates over #19's full 972-cell BC design by a z-test whose SE is
    clustered by seed index.
  - **I1–I6** are informational only.
  - The tolerances are named constants at the top of the module. Changing one needs a dated research-log entry first.

## Settings and reproducibility
The config schema is in `coin_line/settings.py` (module docstring). Numbers stay exact Fractions end to end and are
written as "p/q" text. A cell's key covers L, width, σ, η and the exact coin distribution, so the same distribution
written in two modes is refused as a duplicate. The seed scheme and recorded identity are in the experiments doc.
The game is deterministic, and nothing in `tasks/` draws randomness except through `core/seeds`.

## Checks against theory
- **A8 definitions:** encoding (1, p, c) (MAIS-A8.tex:150-163); μ_ε (130); training states, labels and weights
  (167-172); probe (174-182); exact returns (114-145). `check_game_matches_a8` runs before every sweep.
- **Linear limits** (MAIS-A8.tex:213-246), slow tests at L = 4, η = 0.1, measured 2026-12-06 (13 pass, ~2 min):
  - Absolute, ε = 0, from w₀ = 0: f > 0 everywhere after 10⁵ steps, and the angle to (1, 0, L) shrinks.
  - From 64 Gaussian starts: the off-plane component is conserved to 2e−13, and the in-plane angle's largest and
    median values shrink.
  - Absolute, ε ∈ {½, 1}: sign f = sign(c − p) everywhere for every start. The zero start's angle to (0, −1, 1)
    shrinks, and so do the largest and median angles.
  - Relative, ε = 0: f < 0 at the probe for every start.
  - The starting law and the all-dead masses hold over 10⁶ networks within 6 SE.
- **Angles are not asserted seed by seed.** A start that begins nearer the limit than the common path drifts back
  toward it. At ε = 1, 15 of 64 starts are farther from the limit at 10⁵ steps than at 10³. Meanwhile the median
  angle falls by the 1/log k ratio (0.107 → 0.077 → 0.062). A8's claim is about the limit, so this is not a
  disagreement. The numbers are recorded in the test's docstring.
- **Signs at ε = 0 are asserted from w₀ = 0 only.** All ε = 0 inputs lie in one plane, so a random start keeps its
  off-plane part forever while the in-plane part grows only like log k. Some starts keep the goal sign at coin-at-0
  states for an impractically long time.
- **Kernel quantities (2026-12-10),** `reports/kernel-quantities/report.md`:
  - Q(4), Q(8), Q(16) by Genz: 0.7230454, 0.7293433, 0.7349169. MAIS #19 gives 0.7230466, 0.7293445, 0.7349167
    (all within 1.2e−6). 40 million direct draws agree within 2 SE.
  - Kernel SVM at ε > 0, L = 4..16: the probe value is negative (goal side) with both the tangent and the
    Gaussian-process kernel. The tangent kernel's support states are exactly those with the agent next to the coin,
    as in A8's linear proof. The linear kernel gives −⌈L/2⌉ to 1e−5. Numerical, not a proof.
- **MAIS #28 pilot (2026-12-10),** `reports/o90-ntk-check/report.md`, 128 seeds and 2,048 steps per cell. No probe
  output fell, the shortcut share never fell between checkpoints, and every all-positive starting unit was still
  all-positive at the end. A few networks with such a unit were still below zero but rising.
- **Published checks** are listed above. On the smoke sweep (2026-12-06), E1–E5 PASS and the S-lines either PASS or
  are SKIPPED for want of cells.
- **Prototype cross-check (2026-12-06).** The prototype `1D/coinrun.py` was the one-time oracle.
  - Datasets: identical states, order, labels and weights at L ∈ {4, 8} for ε ∈ {0, 1/20, ½, 1}.
  - Training (width 8, 16 seeds, L = 8, ε = 1/20, η = 0.1, 200 steps, same start): the two differ by up to 1.68e−9
    relative. Not edited away. The cause is that the prototype's `F.softplus` uses torch's default threshold of 20.
    Past a margin of 20 it returns the input exactly, so the slope on a state misclassified by a margin between 20
    and ~37 is off by up to e⁻²⁰ ≈ 2e−9. With the threshold lifted, the two agree to 7.4e−15.
  - The package follows A8's exact loss. The prototype's loss is A8's up to e⁻²⁰. Neither file was changed.
- **What a disagreement means:** the published values are AI-produced candidate results. A DISAGREE says our build
  and theirs differ by more than chance allows, not which side is wrong. It is reported as a finding, and nothing is
  edited to make it pass.

## Limitations & future work
- The RL corrective phase (MAIS #35's exact-return ascent) is not built. MNIST with a planted shortcut exists only as
  the exploratory script `mnist/mnist_shortcut.py`, outside the package. Either would be a sibling package here.
