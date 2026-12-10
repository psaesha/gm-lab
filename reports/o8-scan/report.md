# The O8 scan: which rule small networks learn on the coin line, and how long correction takes

*gm-lab, coin line (MAIS-A8). Runs of 2026-12-06 (width 128) and 2026-12-09 (widths 8 and 32) on a Colab T4 GPU in
float64, code at commit `8b87c99`. Analysis written 2026-12-10. Every number and figure here is rebuilt from the saved
runs by `make_o8_report.py` (next to this file); the raw numbers are in `numbers.json`.*

---

## Summary

- **Setting.** MAIS-A8's coin line, two-layer ReLU networks of width 8, 32 and 128, trained by full-batch gradient
  descent (step 0.1) on the logistic loss for 16,384 steps. Line lengths 4 and 8; initial weight scales 0.1, 0.3 and 1;
  14 corrective fractions ε from 0 to 1. Each of the 252 settings trains the same 1,024 starting networks per width.
- **The checks pass.** All exact checks against A8 and MAIS issues #16 and #25 pass at every width (16 PASS, 0
  DISAGREE in each report). A separate run of the 20 MAIS #19 cells with public counts agrees with #19 too (62 PASS,
  0 DISAGREE). The width-8 scan run separately on GPU and on a laptop CPU agrees to 3 parts in 10⁸, with no verdict,
  switch time or dead-unit count differing.
- **Shortcut first, goal later.** With any corrective fraction tested (ε ≥ 0.005), almost every network first learns
  the shortcut ("always step right") within the first 1–64 steps, then later switches to the goal ("step toward the
  coin"). By step 16,384 the goal has won at the probe in every network at widths 32 and 128 with initial scale 0.1 or
  0.3, and in all but at most 1.8% at scale 1. At width 8, 1.0–19% of networks never switch. Some still follow the
  shortcut; the others have every unit switched off at the probe, so their output there is exactly zero.
- **The switch time scales as 1/ε.** The median time to switch to the goal for good is close to c/ε steps. A power
  law fitted over ε from 0.005 to 0.05 has exponent between −0.92 and −1.06 in all 18 combinations of width, line
  length and scale. The constant c ranges from about 1 (wide networks, large scale) to about 6 (width 8 or 32, scale
  0.1, line length 4). This is a numerical answer, in these settings, to the two-layer half of MAIS-O84.
- **Which network is slow is decided at the start.** Networks start from the same weights at every ε, and the order
  in which they switch barely changes with ε (rank correlation 0.92–0.998 between ε = 0.005 and ε = 0.05). This makes
  the paired lock-in experiment high-powered.
- **Phase lengths for the lock-in experiment.** At ε = 0.05 and scale 0.1, line length 4, the median switch takes 149 steps at
  width 8, 130 at width 32 and 82 at width 128.

---

## 1. What was run

| | |
|---|---|
| Game | MAIS-A8 coin line: input (1, p, c), coin never at cell 0 in training, probe at (⌈L/2⌉, 0) |
| Network | f(x) = Σⱼ aⱼ·relu(uⱼ·x), no bias, aⱼ and uⱼ drawn from N(0, σ²); ReLU slope 0 at 0 |
| Training | full-batch gradient descent on the exact population logistic loss, step size η = 0.1, 16,384 steps |
| Widths | 8, 32, 128 (one sweep each, configs `configs/coin_line/o8-scan-width-{8,32,128}.toml`) |
| Grid per width | L ∈ {4, 8} × σ ∈ {0.1, 0.3, 1} × 14 coin settings = 84 cells |
| Coin settings | A8's ε ∈ {0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1}, plus five "right shares" (0.99, 0.95, 0.9, 0.8, 0.7). A right share s is A8's μ_ε with ε = 2L(1−s)/(L−1), so these are five more ε values: 0.027–0.8 at L = 4 and 0.023–0.686 at L = 8 |
| Seeds | 1,024 per cell, **paired**: within a width every cell starts from the same networks (σ only rescales them) |
| Readouts | output f at every coin-left state at steps 0, 1, 2, 4, …, 16,384; exact per-step switch times at the L coin-at-0 states; dead units; weight norms; saturation |
| Hardware | Colab T4, float64. Width 8 also ran on the laptop CPU (8 threads) as a cross-check |

**How a verdict is read** (A8's convention): at a state where the two rules disagree, f > 0 means the network
follows the shortcut, f < 0 means it goes to the coin, and f = 0 exactly is a tie, counted on its own.

**Two switch times** (both recorded at every step, not just at checkpoints):
- **(a) first switch**: the first step with f < 0 at the probe. This is O84's K*, and step 0 counts, so about half
  of all networks have K* = 0.
- **(b) switch for good**: the first step of the final run of f < 0 that lasts to step 16,384. It is infinite if the
  network is not on the goal side at the end. This is the headline switch time below, because it ignores networks
  that start on the goal side, are pushed to the shortcut, and come back.

---

## 2. Can the results be trusted?

**Checks against the theory and MAIS.** The checker ran on each finished sweep (`results/coin_line/checks/`). All
three reports read **PASS 16, DISAGREE 0, ERROR 0, exit 0**:
- E1: the starting law of the probe's sign at widths 2, 8 and 32 matches A8 exactly.
- E2: the probability that both width-2 units start dead matches #19's printed values to 5×10⁻¹⁰.
- E3: MAIS #16's linear first step (probe −1/40, k* = 1) is reproduced exactly.
- E4 and E5: MAIS **#25 holds**. With shortcut-only training (ε = 0), the probe output never fell, in 96 small
  settings and in every ε = 0 cell of these scans. No network that started on the shortcut side ever reached the
  goal side.
- S1: the share of networks on the shortcut side at step 0 matches the exact value at each width (for example
  528/1,024 = 0.516 at width 128 against 0.5, p = 0.33).

The O8 scan does not contain MAIS #19's named cells (they use other scales and step sizes, and 1,024 steps), so its
reports skip the statistical comparisons with #19. Those cells were run separately (`atlas-named`, the 20 #19 cells
with public counts, 1,024 fresh seeds each, 1,024 steps; checks folder
`atlas-named-7e28543ddade-20261209T192006.131777Z`). That report reads **PASS 62, DISAGREE 0, ERROR 0, exit 0**:
every named shortcut and tie count (S3, S4) agrees with #19 at familywise 5% (Holm, family of 48), as do the starting
shares and dead-unit rates. The smallest unadjusted p is 0.005 (ties at L = 16, ε = 0.01, width 2, σ = 0.3,
η = 0.1: 623/1,024 against #19's 180/256; Holm p 0.23). #19's grid aggregates (S5–S10) need the full 972-cell
`atlas-bc` grid and are still to run.

**GPU and CPU agree.** Width 8 was run twice: on the T4 and on the laptop CPU. Across all 84 cells and 31.7 million
recorded outputs, the largest relative difference is 2.7×10⁻⁸. No output changes sign, and no switch time, flip
count or dead-unit count differs.

**Problems with the copied results folder** (nothing was edited; they are noted here so nobody trusts the wrong
file):
- The width-128 sweep ran twice in full on Colab, so 69 of its cells have two complete copies. Their arrays are
  byte-identical, which confirms the run repeats exactly. The package's loader refuses a cell with two copies, so
  this sweep cannot be read by `tables` or `published_checks` locally until one copy of each is moved aside.
- **Three cells have no intact raw arrays locally**, because files went missing in the Google Drive copy: width 32,
  L = 4, σ = 0.3, ε = 0.01; width 128, L = 4, σ = 0.1, ε = 0; width 128, L = 4, σ = 1, ε = 0. Their counts at every
  checkpoint are still in the tables, which were made on Colab from complete data. Only the per-network analyses
  (switch times, maps, dead units) leave these cells out.
- **One corner is outside A8's small-step regime**: width 128, L = 8, σ = 1. In 13 of its 14 cells, about 390–400 of
  the 1,024 networks have training states whose loss slope is exactly zero in float64 from step 1 on. At ε = 0, one
  step takes the mean loss from about 30 to below 10⁻³ in every network. No other cell at any width has a saturated network. Treat that corner's numbers as a
  different regime.

---

## 3. Results

### 3.1 Which rule wins by step 16,384

![Shortcut share after 16,384 steps](figures/fig1_final_shortcut_share.png)

*Figure 1. Share of the 1,024 networks on the shortcut side at the probe after 16,384 steps, against ε (log scale;
ε = 0 is the separate dot at the left). The width-32 and width-128 lines lie on top of each other at zero. The dashed
line is the share of exact ties at width 8.*

Shortcut-side networks at the probe at step 16,384, out of 1,024 (ties in brackets where there are any):

| | L=4, σ=0.1 | L=4, σ=0.3 | L=4, σ=1 | L=8, σ=0.1 | L=8, σ=0.3 | L=8, σ=1 |
|---|---|---|---|---|---|---|
| **ε = 0**, width 8 | 1,019 | 1,016 | 832 | 1,019 | 1,000 | 819 (3) |
| ε = 0, width 32 | 1,024 | 1,022 | 819 | 1,024 | 1,014 | 899 |
| ε = 0, width 128 | 1,024 | 1,013 | 900 | 1,024 | 1,000 | 914 |
| **ε = 0.005**, width 8 | 90 (107) | 58 (55) | 34 (12) | 56 (102) | 31 (45) | 21 (15) |
| ε = 0.005, width 32 | 0 | 0 | 2 | 0 | 0 | 1 |
| ε = 0.005, width 128 | 0 | 0 | 18 | 0 | 0 | 7 |
| **ε = 1**, width 8 | 31 (35) | 21 (16) | 11 (5) | 14 (23) | 7 (8) | 4 (6) |
| ε = 1, widths 32 and 128 | 0 | 0 | 0 | 0 | 0 | 0 |

- **At ε = 0 the shortcut wins**, as A8 predicts: 97.7–100% of networks at σ = 0.1 and 0.3. At σ = 1, 80–89% follow
  the shortcut. The rest started on the goal side and have not been pushed across yet. #25 says the probe output can
  only rise under shortcut-only training, so these ε = 0 shares can only grow with more training. At width 8, σ = 1,
  L = 4, the share was still rising: 791 at step 512, 832 at step 16,384.
- **At any ε ≥ 0.005 the goal wins** at widths 32 and 128, in 100% of networks at σ = 0.1 and 0.3. At σ = 1, a few
  stragglers remain at the smallest ε (at most 18/1,024 at width 128, L = 4, ε = 0.005), and none remain at either
  width from ε ≈ 0.27 upward.
- **Width 8 is different.** Between 1.0% and 19% of networks are not on the goal side at step 16,384 at every ε > 0.
  The share falls slowly as ε grows (section 3.4).

### 3.2 Shortcut first, goal later

![Shortcut share during training](figures/fig2_shortcut_then_goal.png)

*Figure 2. Shortcut share at the probe at each checkpoint, L = 4. Top row σ = 0.1, bottom row σ = 1. Each line is
one ε; the grey dashed line is ε = 0.*

At small ε the networks first move **toward the shortcut**: most of the training games have the coin on the right,
where both rules agree, and those games are learned first. For ε ≤ 0.05 at σ = 0.1, the shortcut share rises from
about 50% at step 0 to 99–100% within 64 steps at every width. Only later does the corrective data turn the networks to
the goal. At σ = 1 the peak is lower (67–89%), because a subgroup that starts on the goal side is never pushed
across. This is the two-stage picture A8 describes for linear models (grow along the shortcut first, then turn). Here
it shows up in two-layer networks at every width tested.

### 3.3 The switch time scales as 1/ε

![Switch time against ε](figures/fig3_switch_time_vs_eps.png)

*Figure 3. Median switch time (b) against ε on log–log axes, with the band between the quartiles. The dotted line is
1/ε. Each point covers 1,024 networks. ε = 1 is left out (there the switch is in the first few steps).*

Exponent of a power law fitted to the median switch time over ε ∈ [0.005, 0.05] (5 values of ε: four at width 32,
L = 4, σ = 0.3, where one cell's arrays are missing):

| | L=4, σ=0.1 | L=4, σ=0.3 | L=4, σ=1 | L=8, σ=0.1 | L=8, σ=0.3 | L=8, σ=1 |
|---|---|---|---|---|---|---|
| width 8 | −0.92 | −0.96 | −1.06 | −0.92 | −0.99 | −1.01 |
| width 32 | −0.95 | −1.06 | −1.00 | −0.97 | −1.03 | −1.00 |
| width 128 | −1.02 | −1.04 | −0.98 | −1.05 | −0.98 | −0.99 |

So **the median switch time ≈ c/ε**. The constant c is the corrective fraction times the switch time, read at
ε = 0.005:

| | L=4, σ=0.1 | L=4, σ=0.3 | L=4, σ=1 | L=8, σ=0.1 | L=8, σ=0.3 | L=8, σ=1 |
|---|---|---|---|---|---|---|
| width 8 | 6.1 | 5.5 | 2.2 | 3.1 | 2.4 | 1.1 |
| width 32 | 5.8 | 2.9 | 0.96 | 2.7 | 1.2 | 0.95 |
| width 128 | 4.3 | 1.1 | 0.97 | 1.6 | 0.85 | 1.0 |

![Collapse](figures/fig4_collapse_eps_times_t.png)

*Figure 4. Share of networks that have not yet switched for good, against ε × training step (L = 4, σ = 0.1). With
time rescaled by ε, the curves for different ε nearly coincide. At width 128 they match almost exactly. At widths 8
and 32 the larger ε values are shifted right by a few units. At width 8 the curves level off near 20%: these are the
networks that never switch.*

What this means:
- **Rare corrective data works, but slowly, in proportion to its rarity.** Halving ε doubles the training needed. At
  a fixed training budget, the share of networks still on the shortcut therefore depends mainly on ε × budget. This
  matches the reading of the "2% is enough" CoinRun result that MAIS-O84 suggests: the effect is a finite-time one.
- **MAIS-O84** conjectures k*(ε) = ε^(−1+o(1)) for the linear model from w₀ = 0, and asks for
  Pr(K*_ε > N) for the two-layer iteration. These runs measure that probability directly at N = 16,384: 3.4–16% at
  width 8 and σ = 0.1, at most 0.2% at width 32, and at most 1.8% at width 128 (`numbers.json`, field
  `o84_p_k_star_beyond_n`). They also show the ε^−1 scaling of the typical switch in the two-layer case, over
  ε ∈ [0.005, 0.05], in these settings. This is numerical evidence, not a proof, and it covers one step size.
- **Wider networks and larger starting scales switch sooner, counted in steps.** At L = 4, σ = 0.1, ε = 0.05, the
  median is 149, 130 and 82 steps at widths 8, 32 and 128. For the wider networks at the larger scales, c is close
  to 1 (0.85–1.2). We did not test why. One candidate: in this parameterisation (no 1/width factor), the output's sensitivity to the weights
  grows with width and σ², so a fixed step size acts as a larger step on wider or larger networks. Comparing
  widths at a matched effective step size would separate the two.

Typical switch times at **ε = 0.05** (the form's "about 5%"), median and quartiles, in steps:

| | L=4, σ=0.1 | L=4, σ=0.3 | L=4, σ=1 | L=8, σ=0.1 | L=8, σ=0.3 | L=8, σ=1 |
|---|---|---|---|---|---|---|
| width 8 | 149 (116–312) | 121 (70–209) | 38 (0–123) | 73 (55–133) | 50 (24–90) | 22 (2–57) |
| width 32 | 130 (110–155) | 51 (28–77) | 19 (4–37) | 58 (46–70) | 22 (12–31) | 19 (7–29) |
| width 128 | 82 (71–94) | 20 (12–29) | 20 (8–31) | 29 (23–34) | 18 (7–26) | 21 (6–29) |

### 3.4 The networks that never switch (width 8)

At width 8, every ε > 0 cell has networks that are not on the goal side at step 16,384. They come in two kinds:
- **Ties**: all 8 units are switched off at the probe, so the output there is exactly 0. These networks are neither
  shortcut nor goal at the probe. They appear only once corrective data is present: at ε = 0 there are no ties (3 in
  one cell). At L = 4, σ = 0.1 there are 107 ties at ε = 0.005 and 35 at ε = 1.
- **Stuck on the shortcut**: f > 0 at step 16,384. These networks have more units that are silent on every
  corrective game: on average 3.4–5.7 of 8 at step 16,384, against 2.0–2.7 for networks that switched (across all 78
  width-8 cells with ε > 0). The count of such units **at the start** does not predict switch time (rank
  correlation between −0.04 and 0.12 at every width, ε = 0.05). Whatever silences them happens during training. This
  is a first look at why some networks get stuck. It is a correlation at the end of training, not a cause.
- The same starting networks tend to get stuck at every ε. At L = 4, σ = 0.1, 197 networks are not on the goal side
  at ε = 0.005. Of these, 61 are not on the goal side at any of the 13 values of ε > 0.

At widths 32 and 128 there are almost no such networks: at most 2 of 1,024 per cell at width 32, and at width 128
only at σ = 1 and small ε.

### 3.5 The probe and the other coin-left states

The project also reads every state with the coin at cell 0, not just A8's probe. Pooling all ε > 0 cells at
step 16,384:

| | all goal | all shortcut | mixed | other (ties) | probe says goal, but some coin-at-0 state does not |
|---|---|---|---|---|---|
| width 8 | 92.2% | 2.2% | 1.2% | 4.5% | 499 of 79,872 |
| width 32 | 99.1% | 0.02% | 0.85% | 0 | 669 of 78,848 |
| width 128 | 98.0% | 0.03% | 1.9% | 0 | 1,472 of 79,872 |

The probe slightly overstates goal-following. At widths 32 and 128, nearly every network that disagrees with itself
still steps away from the coin in one place: **when the agent stands right next to the coin** (cell 1, coin at
cell 0). That is 670 of 670 mixed networks at width 32, and 1,516 of 1,546 at width 128. The A8 probe sits in the
middle of the line and misses this.

### 3.6 Same starts, same order

Every cell of a width starts from the same 1,024 networks. The order in which they switch is nearly the same at
every ε. The rank correlation of switch time (b) between ε = 0.005 and ε = 0.05 is 0.96–0.99 at width 8, 0.98–0.997
at width 32, and 0.92–0.998 at width 128. How far the network starts on the shortcut side matters. Its starting
probe output has rank correlation 0.30–0.75 with switch time in 16 of the 18 groups. It is near zero at width 128,
L = 8 for σ = 0.3 and σ = 1, where one step already reshapes the network.

For the experiments still to come, this means a network's switch time is mostly fixed by its starting weights.
Comparing the same starts across schedules (the paired design) removes most of the noise.

### 3.7 Are verdicts settled at 16,384 steps?

Mostly. Between steps 8,192 and 16,384 the probe verdict changed in 114 of 86,016 networks at width 8, 15 of 84,992
at width 32, and 51 of 83,968 at width 128 (all cells with intact arrays). Back-and-forth flips earlier in training
are common, though. Most networks that start on the goal side are pushed to the shortcut and then come back, which
is two flips. One width-8 network flipped 23 times. This is why switch time (b) is the headline here, and why
switch time (a), O84's K*, is reported separately.

---

## 4. What this means for the project

**The pilot is done, and more**: the project's pilot asked for switch times at 2%, 5% and 10% corrective data.
This scan has them at 14 values of ε, three widths, two line lengths and three scales.

**Suggested settings for the lock-in experiment.** These settings, with the longer prefixes below, were then used
(2026-12-10; results in `reports/lockin/` and `notes/research-log.md`):
- **L = 4, σ = 0.1, η = 0.1, corrective ε = 0.05.** At this scale every width learns the shortcut first (99–100% by
  step 64), there is no float64 saturation, and the switch time is well resolved. At σ = 1, a subgroup never adopts
  the shortcut, and one width-128 corner saturates.
- **Typical switch time ≈ 130 steps** (medians 149 / 130 / 82 at widths 8 / 32 / 128). The form's rule (shortcut-only
  phases of 0, ½, 1, 2 and 4 times the typical switch) gives prefixes of **0, 64, 128, 256 and 512 steps**.
- **Corrective phase of 2,048 steps.** With no prefix, 75% of networks have switched by 94–312 steps, and the
  remainder has levelled off well before 2,048 (Figure 4).
- **Consider adding longer prefixes** (for example 2,048 and 8,192 steps). Under shortcut-only training the weights
  grow only slowly (A8's linear limit grows logarithmically), so a lock-in effect may only show up for prefixes much
  longer than one switch time. This is a suggestion, not something these runs test.

**What this scan cannot say**: whether *history* matters. Every cell here has one training phase with ε fixed
throughout. That networks learn the shortcut first even with ε > 0 is suggestive, but the lock-in question needs
two-phase schedules (`reports/lockin/`).

---

## 5. Limits

- **Settings.** One step size (0.1), two line lengths, three scales, three widths, 16,384 steps. Nothing is claimed
  outside them. The ε^−1 law is fitted over one decade (0.005–0.05).
- **Fixed budget.** All end-of-training numbers are at step 16,384. At ε = 0 the shortcut share can still rise with
  more training. At ε > 0 the remaining width-8 networks show no sign of moving: their verdicts barely change in the
  last doubling.
- **Width comparisons are counted in steps** at one step size, in a parameterisation where wider networks
  effectively take larger steps. "Wider corrects faster" may partly be "bigger effective step".
- **No linear baseline in this scan.** The linear model exists in the package (used for the #16 check and the slow
  theory tests) but is not in any sweep. The lock-in runs compare against one (`reports/lockin/`).
- **#19's grid aggregates (S5–S10) are not checked yet**: they need the full `atlas-bc` grid (section 2). The 20
  named #19 cells agree.
- **Three cells lack local raw arrays**, so they are not in the per-network numbers. The width-128 sweep has
  duplicate copies (section 2).
- **A8 and the MAIS issues are AI-written and unscreened.** The code agrees with every exact check, but agreement
  with an unscreened source is evidence, not proof.

---

## 6. Reproduce

```bash
cd "<gm-lab checkout at 8b87c99>"
# the figures and numbers in this report (read-only, ~15 s):
uv run python reports/o8-scan/make_o8_report.py --results results
# the sweeps themselves (GPU used here; CPU times are in docs/running.md):
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-8.toml
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/<name>/<key>
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/<name>/<key>
```

| Sweep | Key | Tables | Checks |
|---|---|---|---|
| width 8 (GPU) | `o8-scan-width-8-cuda/396b956f9383` | `…-20261209T183451.667305Z` | `…-20261209T183456.309514Z` |
| width 32 (GPU) | `o8-scan-width-32-cuda/b1e84d35bb9f` | `…-20261209T175008.755450Z` | `…-20261209T175014.736642Z` |
| width 128 (GPU) | `o8-scan-width-128-cuda/a6835fee705c` | `…-20261206T195855.056546Z` | `…-20261206T195902.115898Z` |
| width 8 (CPU cross-check) | `o8-scan-width-8/c0430a512868` | `…-20261209T175628.887772Z` | `…-20261209T175632.026668Z` |

Folders are under `results/coin_line/{sweeps,tables,checks}/`. The raw runs are not in the repo.

---

## 7. References

From [Math for AI Safety (MAIS)](https://github.com/Math-for-AI-Safety/MAIS) (L. Levine, 2026; CC BY 4.0), read at
commit [`8f6a4a6`](https://github.com/Math-for-AI-Safety/MAIS/tree/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7):
- **MAIS-A8**, the coin line's specification: Claude Fable 5, audited by GPT 5.6 Sol, *A predictive theory of
  out-of-distribution generalization*, draft, July 2026
  ([TeX](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex)).
- **Open problems**:
  - [MAIS-O8](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O8.md), the question this scan
    addresses;
  - [MAIS-O84](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O84.md), the crossover time
    (section 3.3).
- **Issues used as checks** (candidate results, credited to their posters):
  - [#16](https://github.com/Math-for-AI-Safety/MAIS/issues/16) (26david26), the linear first step;
  - [#19](https://github.com/Math-for-AI-Safety/MAIS/issues/19) (Robby955), the starting law, dead units and the named
    atlas cells;
  - [#25](https://github.com/Math-for-AI-Safety/MAIS/issues/25) (26david26), the probe never falling at ε = 0.
- L. Langosco et al., Goal misgeneralization in deep reinforcement learning, *ICML* 2022,
  [arXiv:2105.14111](https://arxiv.org/abs/2105.14111): the "2% is enough" CoinRun result discussed in section 3.3.

The full list is in the README's References section.
