# gm-lab — system map

Research code for goal misgeneralisation, built first for MAIS-A8's coin line. This file is the as-built map of the
code. What the project asks is in `README.md`; how to run it is in `docs/running.md`.

## How the pieces connect

```
configs/coin_line/*.toml
   │  core/config_reading  →  tasks/coin_line/settings  (frozen SweepConfig, cells, keys)
   ▼
experiments/coin_line/baseline ── per cell ──► experiments/coin_line/cell
   │  core/sweep_folder + core/run_folder         │ tasks/coin_line/game (A8-checked data)
   │  (write-once folders, lock, resume)          │ models/two_layer_relu (seeded starts)
   │                                              │ training/train (full-batch GD, every seed at once)
   │                                              │ readouts/* (verdicts, switch times, dead units)
   ▼                                              ▼
results/coin_line/sweeps/<name>/<key>/cells/<attempt>/  identity.json · arrays.npz · summary.json · status.json
   │
   │  analysis/load_runs (only verified, complete cells)
   ├──► experiments/coin_line/tables            → results/coin_line/tables/…   (CSV)
   └──► experiments/coin_line/published_checks  → results/coin_line/checks/…   (report vs MAIS #16/#19/#25)
```

- **core/** — plumbing that knows no task: the exact config reader, seeds, write-once run and sweep folders, the run
  identity, the runtime (float64, pinned threads, device) and logging. It is the only code that writes under
  `results/`. → `src/gm_lab/core/architecture.md`
- **tasks/** — one package per task. `coin_line/` holds A8's game, the config schema, the published MAIS values and
  checks, the summaries, the steps the coin-line flows call, and the exact infinite-width kernel quantities
  (`kernel_theory.py`, used by `reports/kernel-quantities/` and the O90 configs). → `src/gm_lab/tasks/architecture.md`
- **models/** — A8's two-layer ReLU network (no bias) and a linear model. Seeds are stacked on the leading axis, and
  every seed's start comes from its own generator.
- **training/** — the stable logistic loss, closed-form per-seed gradients (ReLU slope 0 at 0), phases and doubling
  checkpoints, and `train_schedule`, which trains every seed at once and tracks the coin-at-0 signs every step.
- **readouts/** — what a network learned: verdicts (shortcut / goal / tie), per-network state maps, exact switch
  times, dead units (with the exact all-dead probability), and diagnostics.
- **analysis/** — `load_runs` (the only reader of results; refuses anything unverified) and `statistics`
  (Wilson, exact binomial and Fisher, Holm, clustered standard errors; standard library only).
- **experiments/coin_line/** — five flows: baseline, cell, tables, published checks and estimate.
  → `src/gm_lab/experiments/coin_line/architecture.md`

The models, training, readouts and analysis subsystems are small helper libraries. Their module docstrings are their
documentation, and the experiments doc describes how they are used.

## Where things are written
- `results/` — run output, git-ignored. It is write-once: nothing in gm-lab deletes or edits a run.
- `reports/<analysis>/` — one folder per analysis: a read-only script that rebuilds the analysis's `numbers.json` and
  figures from saved runs, and the committed outputs. `reports/tara-report/` draws its figures from the other
  reports' numbers only.
- `notes/research-log.md` — predictions written before each run, and observations after.
- `notes/mais-drafts/` — drafts of comments for the MAIS issue tracker. Nothing in the code posts anything.

## Outside the package
- `1D/coinrun.py` — the first coin-line prototype, a single script. It ran the lock-in and scale-matched experiments
  (`reports/lockin/`). The package never imports or reads it, and lint skips it. It draws every seed from one shared
  generator, so its networks differ from the package's at the same seed.
- `mnist/` — the exploratory MNIST planted-shortcut script and its Colab notebook (`reports/mnist/`). Not part of the
  package; lint skips it.
- `notebooks/colab_gpu.ipynb` — runs a coin-line sweep on a Colab GPU with the package's own commands. Lint skips it.
