# Running gm-lab

Everything here runs from the repo root. The [README](../README.md) says what the project asks and what it found.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.13. Tested on Linux.

```bash
git clone https://github.com/psaesha/gm-lab.git
cd gm-lab
uv sync
```

`uv sync` installs the locked versions into `.venv`. PyTorch comes from PyTorch's CPU-only index, so there is no
CUDA download. To run on a GPU, use the Colab notebook (below).

## Quick check (seconds)

From the repo root:

```bash
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/smoke.toml   # 28 small cells
ls results/coin_line/sweeps/smoke/                                                             # the 12-character sweep key
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/smoke/<sweep key>
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/smoke/<sweep key>
```

The checks should end with `PASS 20, DISAGREE 0, SKIPPED 52, ERROR 0, INFO 3; exit 0`. The smoke config is too
small for the statistical checks, so they are skipped.

## Running the coin-line sweeps

Every sweep is one config file. `baseline`, `tables` and `published_checks` take `--results <folder>` (default:
`results/` in the repo root); `estimate` writes nothing.

```bash
uv run python -m gm_lab.experiments.coin_line.estimate  --config configs/coin_line/<config>.toml   # predicts time; writes nothing
uv run python -m gm_lab.experiments.coin_line.baseline  --config configs/coin_line/<config>.toml   # trains; rerun to resume
uv run python -m gm_lab.experiments.coin_line.tables           --sweep results/coin_line/sweeps/<config>/<sweep key>
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/<config>/<sweep key>
```

`<sweep key>` is the 12-character folder name under `results/coin_line/sweeps/<config>/`. It also appears on every
log line of the sweep as `run=<config>-<key>-<stamp>`.

| Config | What it is | Cells | CPU, predicted (8 threads) | Colab T4 GPU, measured |
|---|---|---|---|---|
| `smoke` | every coin mode at tiny size (16 seeds, 64 steps) | 28 | ~1 s | — |
| `atlas-named` | the 20 MAIS #19 cells with public counts (1,024 seeds, 1,024 steps) | 20 | ~3.3 min | — |
| `atlas-bc` | MAIS #19's full 972-cell grid (256 seeds, 1,024 steps); no results yet | 972 | ~2.9 h | — |
| `o8-scan-width-8` | the O8 scan at width 8 (1,024 paired seeds, 16,384 steps) | 84 | ~3.3 h (took 2.1 h) | 0.6 h |
| `o8-scan-width-32` | the same at width 32 | 84 | ~13 h | 1.0 h |
| `o8-scan-width-128` | the same at width 128 | 84 | ~59 h | 2.9–3.0 h |
| `o90-ntk-pilot` | the MAIS #28 check, small (128 seeds, 2,048 steps) | 24 | ~2 min | — |
| `o90-ntk-check` | the MAIS #28 check, full (1,024 seeds, 16,384 steps); no results yet | 24 | ~3.8 h | — |

The CPU column is the `estimate` command's prediction on the author's laptop (2026-12-10). It runs high: the width-8
scan predicted 3.3 h and took 2.1 h. The GPU column gives the measured wall times of the runs behind the O8 report.

**Run long sweeps from a separate copy of the code.** A sweep's folder is keyed by the config, the package's source
code and the library versions. If any `.py` file in `src/gm_lab/` changes while a sweep runs, rerunning the command
starts a new sweep folder instead of resuming. A separate worktree keeps the running code fixed:

```bash
git worktree add ../gm-lab-run HEAD
cd ../gm-lab-run && uv sync
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/<config>.toml --results ../gm-lab/results
```

Run it in `tmux` or under `nohup`. Ctrl-C is safe: the cell in progress is marked interrupted, and rerunning the same
command from the same copy skips every finished cell.

### On a Colab GPU

Open [`notebooks/colab_gpu.ipynb`](../notebooks/colab_gpu.ipynb) with a Colab GPU runtime and run the cells in order.
It clones this repo, builds Python 3.13 with CUDA PyTorch and checks the GPU against the CPU on the smoke config.
Then it estimates the time, launches one O8 scan in the background (only after you set `LAUNCH = True`) and copies
results to Google Drive every 10 minutes. The GPU configs it writes are the repo's configs with `-cuda` added to the
name and `device = "cuda"`. A new Colab session starts with an empty disk, so restore from Drive (step 9) before
resuming, or the sweep starts again from scratch.

## The other experiments

These live outside the package and save to their own folders under `results/`.

**Lock-in and the scale-matched control** use the prototype `1D/coinrun.py` on the CPU. The full grid takes about
15 minutes, and the scale-matched runs about 11:

```bash
# shortcut-only phase of P steps (none for P = 0), then 2,048 corrective steps at eps = 0.05
for model in "relu 8" "relu 32" "relu 128" "linear 8"; do
  set -- $model
  for P in 0 64 128 256 512 2048 8192; do
    phases="0.05:2048"; [ "$P" -gt 0 ] && phases="0:$P,0.05:2048"
    uv run python 1D/coinrun.py --model-type "$1" --width "$2" --line-length 4 --init-scale 0.1 \
        --step-size 0.1 --n-seeds 1024 --seed 0 --phases "$phases" --no-plots \
        --out-dir "results/coin_line/lockin-20261210/$1-m$2-P$P"
  done
done
```

Each scale-matched run is the same command with `--phases "0.05:2048"`, the out-dir
`results/coin_line/scale-match-20261210/<model>-m<width>-P<P>`, and `--init-scale` set to that run's
`matched_init_scale` in
[`reports/lockin/numbers_scale_match.json`](../reports/lockin/numbers_scale_match.json). The same seed draws the same
starting weights, so this rescales each network's own start.

**MNIST.** [`mnist/mnist_shortcut.py`](../mnist/mnist_shortcut.py) downloads MNIST on first use. The runs used a Colab
L4 GPU, which took about 25 minutes for the patch run and 65 for the colour run; the Colab notebook
[`mnist/mnist_colab.ipynb`](../mnist/mnist_colab.ipynb) launches them in the background:

```bash
uv run python mnist/mnist_shortcut.py --smoke --out results/mnist-smoke                 # seconds
uv run python mnist/mnist_shortcut.py --n-networks 1024 --out results/mnist             # the patch run
uv run python mnist/mnist_shortcut.py --n-networks 1024 --shortcut background --out results/mnist
```

**Kernel quantities** need no training (about 2 minutes on a CPU):

```bash
uv run python reports/kernel-quantities/make_kernel_quantities.py
```

## Rebuilding the reports

Each report script only reads saved runs and writes next to itself. The raw runs are not in the repo (about 3 GB), so
these need the runs above in `results/`.

```bash
uv run python reports/o8-scan/make_o8_report.py --results results
uv run python reports/lockin/make_lockin_figure.py --results results
uv run python reports/mnist/make_mnist_figure.py --run results/mnist/<patch run> --colour-run results/mnist/<colour run>
uv run python reports/o90-ntk-check/make_o90_check.py --sweep results/coin_line/sweeps/o90-ntk-pilot/<sweep key>
uv run python reports/tara-report/make_report_figures.py      # reads only the numbers already in reports/
```

`make_o8_report.py` reads the exact sweeps listed in section 6 of the O8 report by name and key, and a new run gets a
new key. Edit the table at the top of the script (`SWEEPS`, `CPU_WIDTH_8`) to point at your own sweeps.

## Reading the results

**Exit codes** (all coin-line commands):

| Code | Meaning |
|---|---|
| 0 | success; for `published_checks`, no DISAGREE and no ERROR |
| 1 | a config error, a game check that failed, a cell that failed, or a published-checks DISAGREE |
| 2 | could not run: sweep locked, sweep incomplete or ambiguous, no GPU, a check raised, anything unexpected |
| 130 | Ctrl-C (the cell in progress is marked `failed: interrupted`; rerun from the same code to resume) |

**A DISAGREE** means our build and a published MAIS value differ by more than chance allows. It doesn't say which
side is wrong, since the MAIS values are AI-produced candidate results. Read the checks folder's `report.md`, rerun
the disagreeing cells with a fresh `run_seed`, and record it in `notes/research-log.md`. Nothing is edited to make
it pass.

**Tables.** `tables` writes `by_checkpoint.csv` (one row per cell and checkpoint) and `by_cell.csv` (one row per cell)
into `results/coin_line/tables/<config>-<key>-<stamp>/`.
- `proxy`, `goal` and `tie` count networks with f > 0, f < 0 and f exactly 0 at the probe. `proxy_share` is A8's q̂,
  with Wilson 95% bounds.
- The `map_*` columns classify each network over all L states with the coin at cell 0: all goal, all shortcut, mixed,
  or tied.
- Switch times in `by_cell.csv` are exact training steps, not rounded to checkpoints. `median_first_goal_step` counts
  networks that start on the goal side as step 0, so it is not the time to switch. Use `median_goal_since_step`, the
  start of the final run on the goal side.
- Every column is defined in [`src/gm_lab/experiments/coin_line/architecture.md`](../src/gm_lab/experiments/coin_line/architecture.md).

**Folders are write-once.** Each cell attempt gets its own folder, and nothing in gm-lab edits or deletes a run. A
folder whose `status.json` still says `running` (or has no status) was killed mid-run, by a power loss, `kill -9` or
a closed terminal. It is never read as data, and the next run makes a fresh attempt beside it. Removing old attempts
is up to you.

## Development

```bash
uv run pytest tests/<area>/<file>.py                                   # slow tests are skipped by default
uv run pytest -m slow tests/tasks/coin_line/test_linear_limits.py      # A8's linear-limit theory checks, ~1–2 min
uv run ruff format --check . && uv run ruff check . && uv run pyright  # format, lint, types
```

A test marked `published` compares the code with a value from a MAIS issue. If one fails, that is a finding to
report; the test is never edited to pass.
