# gm-lab

Goal misgeneralisation experiments: when the intended goal and a shortcut both fit the training data, which one does
a network learn, and can later training fix it? The first task is MAIS-A8's one-dimensional coin line. The map of
the code is in `architecture.md`.

## Setup

```bash
cd "/home/saesha/TARA Project/gm-lab"
uv sync          # Python 3.13; torch comes from the CPU-only index (no CUDA download)
```

## Tests

```bash
uv run pytest tests/<area>/<file>.py                                   # targeted (slow tests are skipped by default)
uv run pytest -m slow tests/tasks/coin_line/test_linear_limits.py      # A8's linear-limit theory checks, ~2 min
uv run ruff format --check . && uv run ruff check . && uv run pyright  # format, lint, types
```

A failing test marked `published` compares against a MAIS issue. Report it, and never edit it away.

## Smoke run and time estimates

```bash
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/smoke.toml   # 28 cells, seconds
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/<config>.toml # writes nothing
```

The estimates below were measured on 2026-12-06 with 8 threads, torch 2.15 CPU and float64. The ranges are two runs.

| Config | Cells | Wall time | CPU-minutes | Peak memory | Disk |
|---|---|---|---|---|---|
| `smoke` | 28 | ~1 s | ≈ 0 | < 1 MB | < 0.01 GB |
| `atlas-named` | 20 | ~3.5 min | ≈ 28 | 642 MB | 0.08 GB |
| `atlas-bc` | 972 | ~3.3 h | ≈ 1,570 | 255 MB | 1.81 GB |
| `o8-scan-width-8` | 84 | ~3.4–3.7 h | ≈ 1,650–1,790 | 64 MB | 0.37 GB |
| `o8-scan-width-32` | 84 | ~15–16 h | ≈ 7,150–7,900 | 258 MB | 0.44 GB |
| `o8-scan-width-128` | 84 | ~61–71 h | ≈ 29,400–33,900 | 1,032 MB | 0.70 GB |

## Launch runbook

Write your predictions in `notes/research-log.md` **before** each launch. Run long sweeps in `tmux` or under
`nohup`.

For a run of several hours, launch from a frozen copy of the code, so that an edit made meanwhile (by you or by
another agent session) can't restart the sweep. Any `.py` change gives a new sweep key, and a resumed run would start
over in a new folder:

```bash
cd "/home/saesha/TARA Project/gm-lab"
git worktree add ../gm-lab-run <commit>        # the commit you are launching
cd ../gm-lab-run && uv sync
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/<config>.toml \
    --results "/home/saesha/TARA Project/gm-lab/results"
```

Ctrl-C is safe **as long as the code hasn't changed**: rerun the same command from the same copy and it resumes,
skipping finished cells.

```bash
cd "/home/saesha/TARA Project/gm-lab"
# 0. The 20 published #19 cells (~3.5 min), then the checker:
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-named.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-named/<sweep key>
# Steps 1 and 2 take hours: run them from the frozen copy above, with --results set as shown there.
# 1. #19's full behaviour-cloning grid (~3.3 h):
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
# 2. The O8 scan, cheapest width first:
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-8.toml    # ~3.5 h
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-32.toml   # ~15-16 h
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/o8-scan-width-128.toml  # CPU ~3 days, or a GPU
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-128.toml
# after each scan file: tables, then published_checks (the E-checks and S1/S2 apply)
```

`<sweep key>` is the 12-character folder name under `results/coin_line/sweeps/<config name>/`. It also appears in
`run=<name>-<key>-<stamp>` on every log line.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success; for `published_checks`, no DISAGREE and no ERROR |
| 1 | a config error, a game check that failed, a cell that failed, or a published-checks DISAGREE |
| 2 | could not run: sweep locked, sweep incomplete or ambiguous, no GPU, a check raised, anything unexpected |
| 130 | Ctrl-C (the cell in progress is marked `failed: interrupted`; rerun from the same code to resume) |

A **DISAGREE** means our build and a published MAIS value differ by more than chance allows. It does not say which
side is wrong: the MAIS values are AI-produced candidate results. Read `report.md`, rerun the disagreeing cells with a
fresh `run_seed`, and record it in `notes/research-log.md`. Nothing gets "fixed" to make it pass.

## Reading the tables

`tables` writes `by_checkpoint.csv` (one row per cell and checkpoint) and `by_cell.csv` (one row per cell) into
`results/coin_line/tables/<name>-<key>-<stamp>/`.
- At the probe state (agent at ⌈L/2⌉, coin at cell 0), `proxy` counts networks with f > 0 (they follow the
  shortcut), `goal` counts f < 0, and `tie` counts f exactly 0. `proxy_share` is A8's q̂, with Wilson 95% bounds.
- The `map_*` columns classify each network over all L coin-at-0 states: all goal, all shortcut, mixed, or tied.
- Switch times in `by_cell.csv` are exact training steps, not rounded to checkpoints.
- Column definitions are in `src/gm_lab/experiments/coin_line/architecture.md`.

## What a folder still marked "running" means

A cell folder whose `status.json` says `running` (or that has no status) was killed mid-run: power loss, `kill -9`, a
closed terminal. Nothing ever reads it as data. The next run of the same command makes a fresh attempt beside it and
logs the leftover. Nothing in gm-lab deletes run folders, so removing old attempts is your call.
