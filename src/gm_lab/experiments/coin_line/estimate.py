"""
How long a coin-line config will take, before running it
--------------------------------------------------------
Times real training steps on the config's cheapest and heaviest cells and predicts the whole
sweep's wall time, peak memory and disk. Writes nothing.

1. List the cells and their work.
2. Time the cheapest and the heaviest cell for 16 steps after 4 warm-up steps.
3. Fit the per-step cost, then predict total hours, peak memory and disk.
4. Log the prediction in plain lines, and return it.

Command: uv run python -m gm_lab.experiments.coin_line.estimate --config <file>

Docs: ./architecture.md
"""

from collections.abc import Sequence

from gm_lab.core.logging_setup import setup_logging
from gm_lab.core.runtime import pick_device, pin_threads
from gm_lab.tasks.coin_line.command_line import config_arguments, run_command
from gm_lab.tasks.coin_line.estimates import (
    Estimate,
    fit_step_cost,
    log_estimate,
    predict_sweep,
    time_training_steps,
)
from gm_lab.tasks.coin_line.settings import SweepConfig, expand_cells, load_sweep_config

WARMUP_STEPS = 4
TIMED_STEPS = 16


def run_estimate(config: SweepConfig) -> Estimate:
    """Predict the sweep's wall time, memory and disk from two timed cells."""
    # 1. List the cells and their work (cheapest first).
    cells = expand_cells(config)
    # Use the config's threads and device, as the real run will.
    threads = pin_threads(config.threads)
    device = pick_device(config.device)
    # 2. Time the cheapest and the heaviest cell for 16 steps after 4 warm-up steps.
    timings = [
        time_training_steps(config, cell, device, WARMUP_STEPS, TIMED_STEPS)
        for cell in (cells[0], cells[-1])
    ]
    # 3. Fit the per-step cost, then predict total time, peak memory and disk.
    estimate = predict_sweep(config, cells, fit_step_cost(timings), timings, threads)
    # 4. Log the prediction in plain lines, and return it.
    log_estimate(estimate)
    return estimate


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --config, set up logging, and log the estimate."""
    args = config_arguments(argv, with_results=False)
    setup_logging()
    return run_command("estimate", lambda: run_estimate(load_sweep_config(args.config)))


if __name__ == "__main__":
    raise SystemExit(main())
