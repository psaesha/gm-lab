# Coin-line experiments

## Overview

The runnable experiments for MAIS-A8's coin line
([`agendas/A8/MAIS-A8.tex`](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex)
in the MAIS repo, commit `8f6a4a6`; line numbers below refer to it). A config describes a grid of
**cells**. Each cell is one setting (line length L, width m, init scale σ, step size η, coin distribution), and every
seed in it trains at once by stacking weights. The **baseline** sweep trains the cells into a write-once sweep folder
under `results/coin_line/sweeps/`. **Tables** and **published checks** read a finished sweep and each write a new
folder beside it. **Estimate** times a config before anyone runs it. The flows only orchestrate. The game lives in
`tasks/coin_line/` (see `../../tasks/architecture.md`), folders and seeds in `core/` (see
`../../core/architecture.md`), and the maths in `models/`, `training/` and `readouts/`.

## Submodule map

| Flow | File | Trigger |
|---|---|---|
| Baseline sweep | `baseline.py` | `uv run python -m gm_lab.experiments.coin_line.baseline --config <file> [--results <dir>]` |
| One cell | `cell.py` | called by the baseline flow for each cell still to run |
| Tables | `tables.py` | `uv run python -m gm_lab.experiments.coin_line.tables --sweep <sweep folder> [--results <dir>]` |
| Published checks | `published_checks.py` | `uv run python -m gm_lab.experiments.coin_line.published_checks --sweep <sweep folder> [--results <dir>]` |
| Estimate | `estimate.py` | `uv run python -m gm_lab.experiments.coin_line.estimate --config <file>` |

`--results` defaults to `results/` in the repo root. Each `main()` parses its arguments, sets up logging, and hands the flow
to `run_command` (`tasks/coin_line/command_line.py`). `run_command` turns the outcome into an exit code.

---

## Submodule: baseline sweep

### Trigger
The baseline command, run by a person. Rerunning the same command resumes the sweep.

### Purpose
Train every cell a config asks for, so that a later reader gets exactly one verified result per cell. A crash, a
Ctrl-C or a killed machine never leaves half-written data that looks finished.

### Flow (English)
1. List every cell the config asks for, cheapest first.
2. Check the game against MAIS-A8 at every line length and coin setting in the config. If the check fails, stop
   before anything is written.
3. Pin the thread count and pick the device, so reruns repeat exactly.
4. Find or make this sweep's folder from its key. Warn if an unfinished sweep of the same config exists under another
   key (the code changed mid-sweep).
5. Take the sweep's lock, so a second copy can't run the same cells.
6. On the first run, save the sweep's record and config. On later runs, check they match byte for byte.
7. Sort each cell's attempt folders into verified, damaged, abandoned and failed. Log anything left behind by a
   killed run.
8. Record this invocation's start.
9. Run each cell still to run, logging the time left. Stop at the first failure.
10. Record how the invocation ended (complete, failed or interrupted), re-raising any error, and return the summary.

### Helpers
Tier 2 (`tasks/coin_line/`):
- `settings.expand_cells`, `check_game_for_cells`, `sweep_key`, `sweep_record`, `load_sweep_config`.
- `sweep_steps`: `sweep_source`, `warn_about_unfinished_sweeps`, `cells_still_to_run` (raises `AmbiguousCell`),
  `invocation_start_details`, `make_sweep_context`, `SweepProgress`, `finish_invocation`, `sweep_summary`,
  `sweep_run_id`, `CellFailed`.

Tier 1 (`core/`) and tier 2 (`analysis/`):
- `runtime.pin_threads`, `pick_device` (raises `DeviceUnavailable`).
- `sweep_folder.find_or_make_sweep_folder`, `save_or_verify_sweep_records` (raises `SweepRecordMismatch`),
  `record_invocation_start`, `invocation_log_path`.
- `run_folder.sweep_lock` (raises `SweepLocked`).
- `load_runs.sort_cell_folders`.
- `logging_setup.bind_run_id`, `log_to_file`.

## Submodule: one cell

### Trigger
The baseline flow, once for each cell without a verified folder.

### Flow (English)
1. Make the cell's new run folder.
2. Save what this cell will do and mark it running. The record covers the settings, the coin record, the seed
   scheme, the code, the versions, the device and the threads.
3. Build the exact training data, checked against A8, and the watched states.
4. Draw every seed's start from its own generator.
5. Train all seeds at once, recording checkpoints and tracking the signs at the coin-at-0 states every step.
6. Summarise the verdicts, the state map, switch times, dead units and saturation.
7. Save the arrays and the summary, then mark the cell complete with their hashes.

On any exception, including Ctrl-C, the folder is marked `failed` with the reason (`interrupted` for Ctrl-C), and the
error is re-raised unchanged.

### Helpers
- `cell_steps` (tier 2): `make_cell_folder`, `save_cell_identity`, `cell_training_set` (raises `GameCheckFailed`),
  `draw_cell_start`, `train_cell`, `cell_arrays` (via `summaries`), `save_cell_results`, `record_cell_failure`.
- `summaries.summarise_cell` (tier 2).
- `training.train.train_schedule` (raises `NonFiniteTraining`), `models.two_layer_relu.draw_two_layer_start`, and
  `readouts.*` (tier 2).

## Submodule: tables

### Flow (English)
1. Load the sweep's complete cells. Stop with "could not run" if any cell is missing or ambiguous. No folder is made.
2. Make a new tables folder. From here on, every log line carries the folder's name as its run id and also goes to
   the folder's `run.log`, tracebacks included.
3. Save what is being read and with which code, and mark the folder running.
4. Summarise every cell again from its saved arrays, with today's summary code, and lay out both tables.
5. Save both tables and mark the folder complete.
6. Return the folder.

### Helpers
`load_runs.load_sweep` (raises `IncompleteSweep`, `AmbiguousCell`, `CellArraysInvalid`) and the `report_steps`
helpers: `make_report_folder`, `save_report_identity`, `resummarise_sweep`, `save_report_files`,
`record_report_failure`. Also `summaries.sweep_tables`.

## Submodule: published checks

### Flow (English)
1. Load the sweep's complete cells. Stop with "could not run" if any is missing, damaged or duplicated. No folder
   is made.
2. Make a new report folder. From here on, every log line carries the folder's name as its run id and also goes to
   the folder's `run.log`, so a check that raises keeps its full traceback there.
3. Save what is being read and with which code, and mark the folder running.
4. Run the exact checks (#19's analytic tables, #16's first step, and #25 per unit and along each run), then the
   statistical and informational checks wherever the sweep has the cells. Skip the rest, giving a reason.
5. Adjust the statistical checks together for multiple comparisons (Holm), and decide the exit code.
6. Save `report.json` and `report.md` and mark the folder complete.
7. Log the summary line and every DISAGREE or ERROR line, then return the report.

### Helpers
`tasks/coin_line/checks.py`: `run_checks` (a check that raises becomes an ERROR line), `apply_holm`,
`overall_exit_code`, `report_files`, `log_report_summary`. Also the same `report_steps` helpers as tables, and
`analysis/statistics.py`.

## Submodule: estimate

### Flow (English)
1. List the cells and their work.
2. Time the cheapest and the heaviest cell for 16 steps, after 4 warm-up steps.
3. Fit the per-step cost, then predict the total hours, peak memory and disk.
4. Return the estimate (logged). Nothing is written.

### Helpers
`tasks/coin_line/estimates.py`: `time_training_steps`, `fit_step_cost`, `predict_sweep`, `log_estimate`. Also
`run_costs` (work units, bytes).

---

## Data contract

**Folder layout** (all under `--results`, default `results/` in the repo root):

```
coin_line/sweeps/<config name>/<sweep key, 12 hex>/
  .lock  sweep.json  sweep.toml
  cells/<index:04d>-<slug>-<cell key 8 hex>-<UTC stamp>/   identity.json  status.json  arrays.npz  summary.json  run.log
  invocations/<stamp>-start.json  <stamp>-end.json  <stamp>.log
coin_line/tables/<config name>-<sweep key 12>-<stamp>/     identity.json  status.json  by_checkpoint.csv  by_cell.csv  run.log
coin_line/checks/<config name>-<sweep key 12>-<stamp>/     identity.json  status.json  report.json  report.md  run.log
```

- **The sweep key** is SHA-256 over the result-affecting config (everything but the description and the threads),
  the source hash and the library versions. Any code edit therefore starts a new sweep folder, and the
  baseline flow warns about the old, unfinished one.
- **`sweep.json`** holds the resolved config, the keys, and the ordered cell list. Each cell entry has its index,
  slug, cell key, L, width, σ and η as exact text, the coin record, `n_seeds`, `n_steps`, `checkpoint_steps` and its
  work units.
- **`identity.json`** (cell) holds the cell entry, the seed scheme (`run_seed`, `paired`, and the label tuple that
  keys the starts), the sweep key, the source hash, the git commit and dirty flag, the Python/torch/numpy versions,
  the platform, the device, dtype `float64`, and the threads read back. It is written before training starts.
- **`status.json`** has a `state` of `running`, `complete` or `failed`. A complete status records the SHA-256 of
  every result file. A failed status records the reason.

**`arrays.npz`**: 16 arrays, float64 or int64 only, loaded with `allow_pickle=False`. The loader checks every name,
shape and dtype against the cell's `sweep.json` entry. In the shapes below, K is the number of checkpoints, S the
seeds, W = L(L+1)/2 the coin-left states (coin ascending, then agent; the first L are the coin-at-0 states), P = 1
phase, and m the width.

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `checkpoint_steps` | (K,) | int64 | 0, 1, 2, 4, … n_steps; checkpoint k = weights after exactly k updates |
| `phase_end_steps` | (P,) | int64 | global step at which each phase ends |
| `coin_left_outputs` | (K, S, W) | float64 | f at every coin-left state; the probe is column `summary.probe.column` |
| `train_loss` | (K, P, S) | float64 | each phase's exact weighted loss per seed |
| `weight_norms` | (K, S, 2) | float64 | ‖u‖_F and ‖a‖ |
| `dead_on_training` | (K, P, S) | int64 | units dead on each phase's training inputs |
| `dead_on_corrective` | (K, S) | int64 | units dead on the corrective states S₊ |
| `largest_abs_logit` | (K, S) | float64 | max \|f\| over the training and coin-left states |
| `saturated_states` | (K, S) | int64 | training states whose loss slope is exactly 0 in float64 |
| `first_goal_step` | (P, S, L) | int64 | first step with f < 0 at each coin-at-0 state; −1 never |
| `goal_since_step` | (P, S, L) | int64 | start of the final unbroken f < 0 run; −1 if it ends with f ≥ 0 |
| `n_strict_flips` | (P, S, L) | int64 | strict + ↔ − sign changes, skipping zeros |
| `last_strict_flip_step` | (P, S, L) | int64 | step of the last strict flip; −1 none |
| `largest_probe_drop` | (P, S) | float64 | max over steps of max(0, f_{k−1} − f_k)/max(1, \|f_{k−1}\|) at the probe |
| `final_u` | (S, m, 3) | float64 | final first-layer weights |
| `final_a` | (S, m) | float64 | final second-layer weights |

Switch-time arrays are exact to the step. They come from every training step, not from checkpoints.

**`summary.json`** has the sections `cell`, `coin`, `probe`, `exact_all_dead_at_start`, `by_checkpoint` (one row per
checkpoint), `switches` (one entry per phase) and `timing`. The fields are described in
`tasks/coin_line/summaries.py`. Shares carry Wilson 95% intervals.

**Tables.** Both CSVs start with the setting columns: index, slug, line_length, width, init_scale, step_size,
coin_mode, a8_epsilon, right_share, n_seeds, n_steps.
- `by_checkpoint.csv` has one row per (cell, checkpoint). Its columns are step; the proxy/goal/tie counts;
  proxy_share and tie_share, each with Wilson low and high; the map columns (map_all_goal, map_all_shortcut,
  map_mixed, map_tied, map_any_zero); loss mean/min/max; dead_training_mean; all_dead_training; dead_corrective_mean; any_saturated;
  largest_abs_logit; norm_u_mean; norm_a_mean.
- `by_cell.csv` has one row per cell: the setting columns, the final checkpoint's columns exactly as in
  `by_checkpoint.csv`, then exact_all_dead_at_start, ever_goal, never_goal,
  median_first_goal_step, goal_at_end, median_goal_since_step, with_a_flip, with_two_flips, most_flips,
  last_flip_in_second_half, all_coin_at_zero_goal_at_end, largest_probe_drop, seconds, work_units and
  work_per_second. `median_first_goal_step` counts a network that starts with f < 0 as step 0, so it is not a
  switch time; `median_goal_since_step` is.

**How to read a verdict:** at the probe (⌈L/2⌉, 0), f > 0 is the shortcut ("proxy"), f < 0 the goal, and f = 0 a
tie, counted separately. A8's q̂ is proxy / seeds. The per-network map over the L coin-at-0 states is all-goal,
all-shortcut, mixed (both strict signs), or tied (a zero and no opposite strict signs).

## Data store
n/a — no database. Results are write-once files on disk, laid out as above.

## Failure modes & reruns

| What happens | What is left | What a rerun does |
|---|---|---|
| Config invalid | nothing written; exit 1 with the key path | fix the file |
| Game check fails | nothing written; exit 1 listing the bad states | report it; never edit the check |
| Second copy of the same sweep | exit 2 "sweep locked" | wait for the first |
| Ctrl-C mid-cell | that cell `failed: interrupted`; invocation end record `interrupted`; exit 130 | runs only the cells without a verified folder |
| A cell raises (e.g. `NonFiniteTraining`) | cell `failed: <type>: <message>`, traceback in its `run.log`; exit 1 | reruns that cell in a new folder after you fix the cause |
| Machine killed / power loss | cell left `running` (abandoned); no end record | treats it as not done and runs a new attempt; the old folder is logged and kept |
| A result file edited after completion | that folder is `damaged` (hash mismatch); never read | runs a new attempt; the damaged folder stays for inspection |
| Two verified folders for one cell (copied by hand) | — | exit 2 `AmbiguousCell` naming both; a person removes one |
| Code edited mid-sweep | new sweep key, so a new sweep folder | starts from scratch there and warns about the old one; launch long sweeps from a frozen worktree (runbook) to avoid this |
| `sweep.json` differs from this config under the same key | — | exit 2 `SweepRecordMismatch` |
| Tables/checks on an incomplete sweep | nothing written; exit 2 naming the missing cells | finish the sweep first |
| Tables/checks crash after the folder is made | report folder `failed`, traceback in its `run.log`; error re-raised | run again (a new folder) |
| A published check raises | an ERROR line in the report, traceback in the folder's `run.log`; exit 2 | fix the cause, run again |

**Why reruns are safe.** Every attempt is a new folder, and every file is written once (temp file, fsync, read-only,
hard link). Status moves are guarded and atomic. A cell counts as done only with exactly one verified folder. No code
path deletes or edits a result. **A folder still marked `running`** is a killed attempt. Readers never trust it, and
the next run makes a fresh one beside it.

## Load & cost
n/a for outside systems — everything runs on the local CPU or a Colab GPU. Predicted with `estimate`
(8 threads on a 16-core laptop, torch 2.15 CPU, float64). The ranges are runs on 2026-12-06 and 2026-12-10; the
o90 rows were estimated on 2026-12-10 only.

| Config | Cells | Predicted wall time | CPU-minutes | Peak working memory | Disk |
|---|---|---|---|---|---|
| `smoke` | 28 | ~1 s | ≈ 0 | < 1 MB | < 0.01 GB |
| `atlas-named` | 20 | ~3.3–3.5 min | ≈ 26–28 | 642 MB | 0.08 GB |
| `atlas-bc` | 972 | ~2.9–3.3 h | ≈ 1,410–1,570 | 255 MB | 1.81 GB |
| `o8-scan-width-8` | 84 | ~3.3–3.7 h | ≈ 1,590–1,790 | 64 MB | 0.37 GB |
| `o8-scan-width-32` | 84 | ~13–16 h | ≈ 6,320–7,900 | 258 MB | 0.44 GB |
| `o8-scan-width-128` | 84 | ~59–71 h | ≈ 28,300–33,900 | 1,032 MB | 0.70 GB |
| `o90-ntk-pilot` | 24 | ~2 min | ≈ 14 | 170 MB | 0.02 GB |
| `o90-ntk-check` | 24 | ~3.8 h | ≈ 1,840 | 1,359 MB | 0.17 GB |

The estimate runs high. The width-8 O8 scan took 2.1 h on this CPU, against 3.3–3.7 h predicted. Measured wall times
on a Colab T4 GPU (float64, `notebooks/colab_gpu.ipynb`): 0.6 h at width 8, 1.0 h at width 32, and 2.9–3.0 h at
width 128.

## Security
- **Configs** are the only input. One reader parses them (1 MB cap, decimals kept exact) into frozen objects that
  refuse unknown keys. There are range checks on every field, a cap of 10,000 cells, and a 4 GB per-cell memory cap.
  A hostile config can at worst ask for a long run, which `estimate` shows first.
- **Saved runs** are read only through `load_sweep`, which uses `allow_pickle=False`, checks every name, shape and
  dtype, and checks every file's hash against the completion record. A truncated, edited or object array is refused.
- **Names in paths** (config names) are lower-case letters, digits and hyphens only.
- No secrets and no personal data. The identity records no host or user name.

## Outside-systems contract
- **MAIS GitHub: no contract change — read-only.** Published values were copied into `tasks/coin_line/published.py`
  on 2026-12-05. Nothing is ever posted.
- Colab/GPU: `device = "cuda"` is accepted. The shipped configs all use the CPU; `notebooks/colab_gpu.ipynb` writes
  copies with `-cuda` added to the name and `device = "cuda"`, outside the repo. Each sweep saves its own config.

## Tests

**Layer 1 — platform mechanics** (`tests/core/test_platform_mechanics.py`): torch's ReLU slope at exactly 0 is 0;
seeded CPU generators repeat golden draws; `logaddexp` and `sigmoid` stay exact at extreme margins; `os.link` refuses
an existing name; `np.load` without pickle refuses object arrays; `tomllib` keeps decimals exact; a flock is released
when its holder dies; `-m slow` overrides the default skip; float64 is IEEE double.

**Layer 2 — helpers:** most helper modules have their own test file. The cell, sweep and report step modules
(`tasks/coin_line/{cell,sweep,report}_steps.py`) are thin wrappers over core helpers. They are tested through the
flow, resume and smoke tests below. For this subsystem:
- `tests/tasks/coin_line/test_summaries.py`: hand-built records give hand-checked summaries and table rows.
- `test_checks.py`: every exact and statistical check fires on a known-bad input and passes on a known-good one;
  missing cells give SKIPPED with a reason; a raising check gives ERROR and exit 2; the smallest-gap arithmetic;
  the report header and its byte-identical rerun.
- `tests/analysis/test_statistics.py`: reproduces #19's printed Wilson, Fisher and Holm numbers. Its calibration
  simulation checks the S5-style family: at most 10% false alarms, and a 5-point shift is caught in at least 95% of
  replicates for independent and half-correlated starts. Under perfectly correlated pairing only calibration is
  pinned: power there measured 93–97%. No shipped config runs the aggregates on paired starts.

**Layer 3 — flows with helpers mocked** (`tests/experiments/coin_line/`):
- `test_cell.py`: identity before the starts; a training error marks the cell failed and saves nothing; Ctrl-C
  marks it interrupted and re-raises.
- `test_baseline.py`: step order; a failed game check makes no folder; it stops at the first failed cell and names
  it; the end record is written on interrupt; a held lock runs no cell; time left is logged after every cell.
- `test_tables_flow.py` and `test_published_checks_flow.py`: order; an incomplete sweep makes no folder; a save
  failure marks the folder failed.
- `test_estimate.py`.
- `test_main_wiring.py`: every `main` wires one flow, and the exit codes are 0/1/2/130.
- `test_baseline_resume.py` (real helpers, tiny config): Ctrl-C at cell 3 leaves cells 1–2 byte-identical and the
  rerun computes only the rest; a finished sweep reruns as a no-op; a code change starts a new sweep and warns about
  the old one; a mismatched record is refused; a second launch gets "sweep locked"; an empty sweep folder left by a
  crash is completed; abandoned and damaged cells are recomputed into new folders; two verified folders stop both
  resume and the loader; description and thread edits keep the sweep; tables twice give identical bytes.

**Layer 4 — smoke end to end** (`test_smoke.py`, seconds), on the 28-cell smoke config:
- the sweep completes;
- counts sum to the seeds;
- paired starts share signs across σ and the coin, and scale by σ²;
- every ε = 0 cell's probe never falls;
- L = 5 uses probe column 2;
- the coin-weights cell records right share 5/8;
- a rerun does nothing;
- two results roots give bit-identical arrays;
- an 8-seed copy reproduces the first 8 seeds to round-off;
- tables have one row per cell and checkpoint;
- published checks pass E1–E5, skip the rest with reasons, exit 0, and repeat identically;
- estimate writes nothing.

**Layer 5 — slow theory checks** (`-m slow`, `tests/tasks/coin_line/test_linear_limits.py`, ~2 min): A8's
linear-limit signs and conserved components, the starting law, and the all-dead masses over 10⁶ networks.

**Layer 6 — full runs (launched by a person):** `atlas-named` then the checker; `atlas-bc` then the checker and the
tables; each `o8-scan-width-*` then the tables and the checker (E-checks and S1/S2 apply). Each is a run of the
commands in the runbook below. The pass condition is a checker exit of 0. Exit 1 is a finding to report.
Results so far: `atlas-named` PASS 62, DISAGREE 0; each O8 scan PASS 16, DISAGREE 0 (the S-lines need #19's cells,
so they are skipped); `atlas-bc` has not been run.

## LLM-judge points
n/a — all assertions are deterministic.

## Settings and reproducibility
- **Config schema:** `tasks/coin_line/settings.py` (module docstring). `configs/coin_line/smoke.toml` is the full
  example. Eight configs ship: smoke (28 cells, 16 seeds, 64 steps), atlas-named (#19's 20 named cells, 1,024
  independent seeds, 1,024 steps), atlas-bc (#19's 972 BC cells, 256 independent seeds, 1,024 steps),
  `o8-scan-width-{8,32,128}` (84 cells each, 1,024 paired seeds, 16,384 steps), and the MAIS #28 / O90 check in
  the NTK parameterisation, `o90-ntk-pilot` (24 cells, 128 paired seeds, 2,048 steps) and `o90-ntk-check` (the
  same cells, 1,024 paired seeds, 16,384 steps).
- **Seed scheme:** seed i of a width-m cell draws from `derive_seed(run_seed, "init", "width=m", "seed_index=i")`, and
  σ only rescales the draw. With `paired = true`, every cell of a width shares starts across L, ε, σ and η, so
  conditions are compared from identical weights, and seed sets nest (the first 8 of 16 are the 8). With
  `paired = false` (the atlas configs, #19's design), the cell key is added to the labels, so each cell draws its own
  starts.
- **What is recorded:** see `identity.json` above. Threads are pinned, so reruns are bit-identical on the same
  machine and versions. Different batch sizes agree to about 1e−12, not bit for bit (batched BLAS rounding).
- **Times:** smoke takes seconds; the full times are in the table above.

## Checks against theory
- **A8 definitions:** network and no bias (MAIS-A8.tex:83-86, 266); ReLU slope 0 at 0 and full-batch GD on the exact
  weights (54-57); μ_ε (130); training states and weights (167-172); probe (174-182); linear limits (213-246). The
  game check (`tasks/coin_line/game.py`) runs before anything is written.
- **torch's ReLU at 0:** measured 2026-12-06 on torch 2.15.0 CPU, `torch.relu` backward at exactly 0 gives slope 0
  (layer-1 test). The package does not rely on it, because its gradients mask with `pre > 0` in closed form.
- **Published checks** (`tasks/coin_line/checks.py`): E1–E5 exact; S1–S10 statistical in one Holm family at 5%
  familywise; I1–I6 informational. The constants are in `tasks/coin_line/published.py`, read 2026-12-05. The report
  header always says these are AI-produced candidate results, unscreened. Definition notes go with S3, S9 and S10.
- **On a DISAGREE** (exit 1): nothing in the code, constants, tolerances or folders changes. Triage:
  1. rerun the exact layer-2 tests;
  2. read the line's definition note;
  3. rerun the disagreeing cells with a fresh `run_seed` and 1,024 seeds;
  4. record it in `notes/research-log.md`.
  Nothing is posted on MAIS by the code.
- **Smoke result (2026-12-06):** 20 PASS, 0 DISAGREE, 52 SKIPPED, 3 INFO; exit 0.

## Launch runbook

```bash
# from the repo root
# 0. The 20 published #19 cells (~3.5 min), then the checker:
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-named.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-named/<sweep key>
#    exit 0 = no disagreement; 1 = at least one DISAGREE (read report.md; nothing gets "fixed"); 2 = could not run
# Steps 1 and 2 take hours: run them from a frozen copy (below), with --results set as shown there.
# 1. #19's full behaviour-cloning grid (~3.3 h; Ctrl-C safe while the code is unchanged; rerun to resume)
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
# 2. Write predictions in notes/research-log.md, then the O8 scan, cheapest width first (in tmux or under nohup):
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-8.toml    # ~2-3.5 h
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-32.toml   # ~13-16 h
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/o8-scan-width-128.toml  # CPU ~2.5-3 days, or a GPU
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-128.toml
# after each scan file: tables, then published_checks (E-checks and S1/S2 apply)
```

`<sweep key>` is the 12-hex folder name under `results/coin_line/sweeps/<name>/`. It is also in the run id
(`run=<name>-<key 12>-<stamp>`) on every log line of the sweep.

**For runs of several hours, launch from a frozen copy of the code.** Any `.py` edit gives a new sweep key, so a
resumed run would start over in a new folder. Ctrl-C is safe only as long as the code hasn't changed.

```bash
# from the repo root
git worktree add ../gm-lab-run <commit>        # the commit you are launching
cd ../gm-lab-run && uv sync
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/<config>.toml \
    --results ../gm-lab/results                # the main checkout's results folder
```

## Limitations & future work
- One training phase per cell. Multi-phase schedules (a shortcut-only phase, then a corrective phase) are supported
  by `train_schedule`'s phases but have no config or flow yet. The lock-in experiments so far used the prototype
  `1D/coinrun.py` instead.
- Speed: about 3.4e7 work units per second on 8 CPU threads, so width 128 takes days on a CPU and about 3 hours on a
  Colab T4.
