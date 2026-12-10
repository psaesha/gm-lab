# Research log

Predictions are written **before** a run is launched, and observations after, each under a dated heading. Never edit
an earlier entry; add a new dated one instead. A disagreement with a published MAIS value is recorded here before
anything else is done about it. Changing a check's tolerance also needs an entry here first, giving the reason.

---

## 2026-12-06 — Before the atlas-bc check

Commands:

```bash
cd "/home/saesha/TARA Project/gm-lab"
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-named.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-named/<sweep key>
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
```

### Predictions (write before launch)

### Observations

---

## 2026-12-06 — Before the O8 scan

Commands:

```bash
cd "/home/saesha/TARA Project/gm-lab"
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-8.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-32.toml
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/o8-scan-width-128.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-128.toml
# after each: tables, then published_checks
```

### Predictions (write before launch)

### Observations

---

## 2026-12-10 — Shortcut-first ("lock-in") grid, and the scale-matched follow-up

Both use the older script `gm-lab/1D/coinrun.py` (not the checked package): L = 4, σ = 0.1, η = 0.1,
1,024 paired networks (seed 0), a fix of 2,048 steps at ε = 0.05.

### Lock-in grid — observations (no prediction was written before this run)

Shortcut-only prefixes of 0, 64, 128, 256, 512, 2,048 and 8,192 steps, then the same fix; widths 8, 32, 128
and the linear model. Folder `gm-lab/results/coin_line/lockin-20261210/`; figure and numbers in
`reports/lockin/`.
- Paired median change in switch time (counted from the start of the fix) after 8,192 prefix steps:
  linear +17 (990 of 1,024 slower); width 8 −47, width 32 −38, width 128 −16 (nearly all faster).
- Width 8: networks that never switch rise from 166 to 176; 10 newly stuck, 0 newly freed.
- No-prefix runs agree with the package's O8 scan at widths 32 and 128 (medians 130 and 82 in both).

### Scale-matched follow-up — prediction (written before launch)

Hypothesis: the prefix speeds up two-layer networks because it makes their weights bigger, and with a
fixed step size bigger weights mean a bigger effective step. Test: run the no-prefix fix from each
network's own starting weights, scaled so the mean weight norm equals the norm after a prefix of P steps
(σ from 0.115 to 0.414 depending on width and P), with no shortcut training.
- If scale explains it: at widths 8, 32 and 128 the scale-matched fresh start is about as fast as the
  run after the prefix (within roughly a quarter of the speed-up).
- The linear model's gradient does not depend on its weights, so a bigger random start should not speed
  it up the same way.
- If the scale-matched start is much slower than after the prefix, the direction the prefix taught
  matters, not only the size.

### Scale-matched follow-up — observations

Folder `gm-lab/results/coin_line/scale-match-20261210/` (24 runs, all complete); figure
`reports/lockin/figures/fig_scale_match.png`, numbers `reports/lockin/numbers_scale_match.json`.
Paired median change in switch time against no prefix, at P = 8,192 (same networks):

| | after the prefix | fresh start, same weight size | prefix minus matched (paired) | never switch, prefix vs matched |
|---|---|---|---|---|
| width 8 | −47 | −67 | +21 (553 slower, 290 faster) | 176 vs 76 |
| width 32 | −38 | −56 | +17 | 0 vs 0 |
| width 128 | −16 | −26 | +10 | 0 vs 0 |
| linear | +17 | +16 | +1 (about even: 512 slower, 506 faster) | 0 vs 0 |

(Corrected 2026-12-10: the linear row's paired difference first read −1. `reports/lockin/numbers_scale_match.json`
gives +1.)

- The size prediction holds, and more than fully: a same-size fresh start is faster than the run after
  the prefix at every width and every P. The prediction's "within about a quarter" was wrong in the
  other direction: what is left over is a cost of the shortcut history itself, +10 to +21 steps at the
  median, already present after 64 prefix steps (+19, +16, +5 at widths 8, 32, 128).
- At width 8 the history also leaves 100 more of 1,024 networks never switching than a same-size
  fresh start (176 vs 76).
- Linear model: as predicted, a bigger fresh start does not speed it up (+3 to +16). After 8,192
  prefix steps it is as slow as a same-size fresh start, so its slowdown is the size of the weights.
- Limits: one setting; "same size" matches the mean weight norm only; the size effect belongs to plain
  gradient descent at a fixed step in this parameterisation and is untested elsewhere.

## 2026-12-10 — MNIST planted shortcut (exploratory extension)

No prediction was written before this run. Script `gm-lab/mnist/mnist_shortcut.py` (untracked, exploratory;
not the gm_lab package), run folder `gm-lab/results/mnist/mnist-shortcut-20261209T200957591947Z/` (Colab L4,
float32, complete, 25 minutes). Figure `reports/mnist/figures/fig_mnist.png`, numbers `reports/mnist/numbers.json`.
1,024 one-hidden-layer networks (width 64), SGD step 0.1, batch 128 shared; a 4×4 patch encodes the label, and on
a share ε of training images it points to a wrong digit; test images always carry a wrong patch.

- Same two stages as the coin line: the patch wins first, the digit later. After 8,192 steps the share of
  conflicting test images labelled by the digit is 86, 78, 64, 52, 38% at ε = 10, 5, 2, 1, 0.5%. Median switch
  (digit share above patch share, for good) at 256, 512, 1,024, 3,840 steps; none at 0.5%. Readouts every 256
  steps, so these are coarse.
- Patch-only training (ε = 0) still teaches the digit: 80–81% clean accuracy after 512 to 32,768 steps, while
  96–99% of conflicting images follow the patch. Unlike the coin line, the shortcut-only data carries goal
  information here (the digit also predicts the label).
- The same fix (8,192 steps at ε = 2%) after 0, 512, 2,048, 8,192, 32,768 patch-only steps: networks on the digit
  side at fix step 768 are 0, 25, 742, 1,023, 1,024; the mean digit share there is 44% vs 50% (none vs 32,768).
  A small shift that crosses the line for all networks at once, because the networks barely differ.
- History leaves no trace at the end of the fix: digit share 63.7–63.9%, clean accuracy 88.7% in every schedule.
- Open: whether the speed-up comes from larger weights (as in the coin line) or from digit features learned during
  the patch-only phase. A size-matched control would separate them; not run.

## 2026-12-10 — Before the MNIST background-colour run (prediction)

Written before any colour run or pilot. Same script and settings as the patch run (1,024 networks, width 64, SGD
step 0.1, batch 128, same schedules), with one change: the shortcut is the background colour instead of the patch.
Each digit stays white; the background takes one of ten colours (a circle of hues around mid-grey, strength 0.5),
one per label; misleading images get a wrong digit's colour; clean test images have a black background. Pixels are
divided by √3 so a colourless image has the same size as in the patch run.

Why: in the patch run, shortcut-only training still taught the digit (81% clean accuracy), and history barely
mattered. A louder shortcut spread over the whole image may leave the digit unlearned during the shortcut-only
phase, which is the coin line's situation (shortcut-only data carries no goal information there).

Predictions (low to moderate confidence on 2 and 3):
1. Every network follows the colour within the first ~8 steps, at least as fast as the patch.
2. During colour-only training the digit is learned much less than with the patch: clean accuracy after 2,048
   colour-only steps well below the patch run's 81% (guess: below 60%).
3. If 2 holds, a long colour-only phase makes the same fix slower than no colour-only phase: the opposite sign
   from the patch run.
4. At the same ε, the switch to the digit comes later than with the patch, and the end digit share is lower.

## 2026-12-10 — Before the O90 / #28 pilot (prediction)

Written before any NTK-parameterization run. Config `configs/coin_line/o90-ntk-pilot.toml`: ε = 0, L = 4 and 8,
NTK widths 1, 16, 81, 256 at NTK steps 0.1, 1 and 10, 128 paired seeds, 2,048 steps. Each NTK setting is run as
A8 training at init scale m^(−1/4) and step η/√m, which is exactly the same training (tested in
`tests/tasks/coin_line/test_kernel_theory.py`). The full version (1,024 seeds, 16,384 steps, about 3.4 h) is
`o90-ntk-check.toml`, for the user to launch.

What MAIS #28 claims (unscreened): at ε = 0 in the NTK parameterization, for every step size, the probe output
never falls, and the share of networks on the shortcut side tends to at least 1 − (15/16)^m, because a hidden unit
whose four start weights are all positive stays on everywhere and pushes the probe output up without limit.

Predictions:
1. In every cell, no network's probe output falls by more than rounding error at any step (#25's per-unit
   result, already checked at other settings).
2. The share on the shortcut side never falls from one checkpoint to the next.
3. Networks with an all-positive unit at the start: at the largest step (NTK time 20,480) every one is on the
   shortcut side by the end. At step 0.1 (NTK time 205) a few may still be on the goal side but climbing; that
   is unfinished training, not a counterexample.
4. So the end share on the shortcut side is at least the share of networks with an all-positive unit, about
   6% / 64% / 99.5% / 100% at widths 1 / 16 / 81 / 256 (minus the unfinished networks at small steps).

## 2026-12-10 — O90 / #28 pilot (observations)

Sweep `results/coin_line/sweeps/o90-ntk-pilot/b890e4cb8bad` (73 s); table in `reports/o90-ntk-check/report.md`.
Against the predictions above:
1. Held: across all 24 cells, no network's probe output fell at any step (largest relative fall exactly 0).
2. Held: the shortcut share never fell between checkpoints.
3. Partly wrong. Every unit that started all-positive was still all-positive at the end, and every such network
   still below zero was rising. But even at the largest step (NTK time 20,480), some were not across: 1 of 78
   (L 4, width 16), 1 of 128 (L 4, width 81), 4 of 78 (L 8, width 16), 1 of 128 (L 8, width 81). At their rise
   over the last doubling, the slowest still need about 4 to 23 more doublings of training. At steps 0.1 and 1
   some need 85–91. So #28's limit is plausible but, for a few networks, not reached at any practical training length.
4. Held, and the bound is loose. At width 16 the end share is 0.86–0.99 against the bound 0.64, because most
   networks without an all-positive unit also end on the shortcut side (50 of 50 at L 4, step 10). At width 1 it
   is 0.25–0.36 against 0.06.
Also: at widths 81 and 256, every one of the 128 networks had an all-positive unit (as expected, since
(15/16)^81 ≈ 0.005).

The full version (`o90-ntk-check.toml`, 1,024 seeds, 16,384 steps, about 3.4 h on 8 threads) is the user's to launch.

## 2026-12-10 — MNIST background-colour run (observations)

Runs `results/mnist/mnist-background-20261210T060218024485Z` and `...T071139495968Z` (Colab L4, float32, about
65 min each). Same settings and seed, and every saved array is byte-identical between the two, so the GPU run
repeats exactly. They are one result, not two samples. Figure and numbers: `reports/mnist/figures/fig_mnist_history.png`,
`reports/mnist/numbers_history.json`. Against the predictions above:
1. Held. 972 of 1,024 networks follow the colour after one step and all of them by step 4 (patch: 662, and all by
   step 16). But the colour is learned less completely: the share of conflicting images labelled by colour after
   2,048 colour-only steps is 76%, against the patch's 98%. It reaches 91% only after 32,768 steps.
2. Wrong in size, right in direction. Clean accuracy after 2,048 colour-only steps is 73.1%, not below 60%
   (patch 80.6%). Unlike the patch, it keeps falling with longer colour-only training: 74.4% after 512 steps, 67.6%
   after 32,768 (the patch stays at 80–81%).
3. Held, but small. The paired change at the end of the same fix, against no colour-only phase, after 512 / 2,048 /
   8,192 / 32,768 colour-only steps:
   - digit share −0.03 / −0.16 / −0.32 / −0.47 points (SE 0.02–0.03);
   - colour share +0.16 / +0.22 / +0.29 / +0.35;
   - clean accuracy −0.10 / −0.24 / −0.40 / −0.56.
   After 32,768 colour-only steps, 737 of 1,024 networks end lower on the digit. The patch run has the opposite
   sign: +0.04 / +0.06 / +0.12 / +0.17 points. During the fix, networks reading the digit more than the colour at
   fix step 768 number 741 with no colour-only phase and 490 after 32,768 steps (1,010 and 847 at step 1,024).
4. Mixed. End digit share and clean accuracy are lower than the patch at every ε (digit share 84/76/62/47/32% vs
   86/78/64/52/38%). But the switch to the digit comes earlier at ε ≥ 2% (median step 128/256/768 vs 256/512/1,024)
   and later only at 1% (4,608 vs 3,840). At 0.5% neither switches within 8,192 steps.
Reading: the shortcut whose training teaches less of the goal leaves a history cost after the fix, as on the coin
line; the shortcut whose training still teaches the goal leaves a small benefit. That is the mechanism the
experiment was built to test, but it is one colour strength and one data order, and the effects are under one
point. Within each ε, all 1,024 networks switch at nearly the same step: they share every batch, so the start
matters little here.

## 2026-12-10 — Why some width-8 networks never switch (read from saved weights)

No prediction was written before this analysis. Read-only: the final weights saved by the O8 scan's GPU sweeps
(commit `8b87c99`) and each network's starting weights, regenerated by the package's start draw (run seed 8, paired).
No training was run. The scripts were scratch analyses, not in the repo; the definition below is enough to recompute.

A **goal unit** is a hidden unit with a negative output weight that is switched on (u·x > 0) for at least one
corrective state (coin left of the agent, coin ≥ 1). Without one, the output on the corrective states cannot go below
zero.

- L = 4, σ = 0.1, ε = 0.05, width 8: all 173 networks not on the goal side at step 16,384 (80 shortcut, 93 ties) have
  no goal unit. In 168 of them every unit is off on all six corrective states, so those states give an output of
  exactly 0 and no gradient. Most started with a goal unit and lost it (67% of the shortcut ones, 83% of the ties).
  16 more networks have no goal unit but are on the goal side at the probe only: they still get corrective states
  wrong.
- Same cell, units matched start to end: 28.5% of units are goal units at the start at every width. At step 16,384
  the share is 18% / 21% / 24% at widths 8 / 32 / 128. Of the starting goal units, 45% / 40% / 32% are lost, and
  3.5% / 5.3% / 6.5% of the other units become one. Networks with none at the end: 189 / 0 / 0. If units became goal
  units independently, 1,024·(1 − share)^m predicts 205 / 0.5 / 10⁻¹².
- All ε > 0 cells at L 4 and 8, σ 0.1 and 0.3: 5,094 width-8 networks are not on the goal side at step 16,384, and
  5,068 of them have no goal unit. At widths 32 and 128 no network lacks one, and none is off the goal side.
- σ = 1 is different: the few wide networks off the goal side (up to 18 of 1,024 at width 128) all have goal units.
  Not examined further.
- Why a lost goal unit is not regained (an argument, not a proof): a unit that is off on a state gets no gradient from
  it (ReLU slope 0 at 0). Every input (1, p, c) has non-negative entries, so the gradient from a "step right" state
  lowers u·x on every state for a unit with a negative output weight. Such a unit can only move away from the
  corrective states. The gap: a unit whose output weight changes sign while it is on for a corrective state. In the
  stuck networks that route is closed in practice, since 168 of 173 have every unit off there.
- At ε = 0.05, L = 4, the corrective states carry 1.875% of the training weight, so the "step right" push dominates
  early.
- Reading: the width effect is a count. Each unit has about the same chance of ending up a goal unit at every width.
  With 8 units about 1 network in 6 draws none and cannot recover; with 32 or 128 units practically none does. This
  sharpens O8 report §3.4, which counted silent units without their output sign and found no link at the start.

### Step-by-step trace — prediction (written before the run)

A CPU retrain of the same cell (L = 4, σ = 0.1, ε = 0.05, 16,384 steps) at widths 8, 32 and 128, with the package's
start draw, training data and gradient, counting goal units at every step.
1. It repeats the saved GPU runs: the same verdicts, and weights within 10⁻⁶ relative.
2. The stuck width-8 networks lose their last goal unit during the shortcut stage, within the first 256 steps, and
   never regain one.
3. At every width, most of the starting goal units that are lost are lost within the first 256 steps.

### Step-by-step trace — observations

Run by the user on the laptop CPU (4 threads), 2026-12-10: 41 s, 174 s and 837 s at widths 8, 32 and 128 (about
18 minutes in all). Scratch script, not in the repo; nothing was written under `results/`. Against the predictions:
1. Held. Verdicts agree with the saved GPU runs for all 3 × 1,024 networks, and the final weights agree within
   2.4×10⁻¹⁵ relative.
2. Held, and earlier than predicted. Every stuck width-8 network (173) has had no goal unit since step 13 or earlier
   (median step 2; about a quarter since step 0), and none regained one.
3. Held. Of the starting goal units lost by step 16,384, the last loss came by step 256 for 99.7% / 99.5% / 97.2% at
   widths 8 / 32 / 128 (by step 16: 99.5% / 97.4% / 85%).

**Correction to the entry above: lost goal units can come back, and new ones form.**
- At width 8, the networks with no goal unit number 75 at step 0, 323 at step 16, and 189 from step 4,096 on.
- 134 networks that had none at step 16 later had one, and all 134 end on the goal side. In 66 of them a starting
  goal unit came back.
- At every width, units that were not goal units at the start became one: 206 / 1,235 / 6,085 are still goal units
  at the end, at a median step of about 150–170.
- By the argument above, the only way to gain a goal unit is the gap it named: a unit that is on for a corrective
  state and whose output weight turns negative. So that gap is a main route, not a corner case. The trace did not
  record output weights, so the route is deduced, not observed.
- Width 32: 2 networks had no goal unit at steps 8–32, and both recovered. Width 128: no network ever had none.

Reading: whether a width-8 network gets stuck is settled in its first ~13 steps. The early "step right" push strips
goal units: the mean per width-8 network falls from 2.28 at step 0 to 1.10 at step 16. Most networks left with none
later rebuild one, but 173 never do. What separates the two groups is not yet checked. One candidate is whether any
unit with a positive output weight is still on for a corrective state; 168 of the 173 have no unit on there at the end.
