"""
Timing a coin-line sweep before running it
------------------------------------------
- time_training_steps(config, cell, device, warmup, steps) -> StepTiming: trains the cell's
  real data at the config's full seed count — warmup steps untimed, then steps timed — and
  reports seconds per step. Nothing is written.
- fit_step_cost(timings) -> (a, b): seconds per step = a·size + b, where
  size = seeds × (training states + L) × width, the per-step work. Two different sizes give a
  line through both points (b may come out negative; predictions are floored at 0); one size
  gives a line through the origin.
- predict_sweep(config, cells, fit, timings) -> Estimate: predicted seconds (Σ steps × cost),
  the largest working set, the bytes written, total work units and steps.
- describe_estimate(estimate) -> list[str]: the plain lines the estimate command logs.
- log_estimate(estimate): logs those lines.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from gm_lab.models.two_layer_relu import draw_two_layer_start
from gm_lab.tasks.coin_line.game import training_data, watched_states
from gm_lab.tasks.coin_line.run_costs import cell_output_bytes, cell_peak_tensor_bytes
from gm_lab.tasks.coin_line.settings import CellConfig, SweepConfig
from gm_lab.training.schedule import PhaseData
from gm_lab.training.train import TWO_LAYER_RELU, train_schedule

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepTiming:
    slug: str
    size: int
    seconds_per_step: float


@dataclass(frozen=True)
class Estimate:
    config_name: str
    n_cells: int
    total_steps: int
    total_work_units: int
    threads: int
    timings: tuple[StepTiming, ...]
    fit: tuple[float, float]
    predicted_seconds: float
    peak_tensor_bytes: int
    output_bytes: int


def step_size_units(config: SweepConfig, cell: CellConfig) -> int:
    """Seeds × (training states + L) × width: the work in one step of this cell."""
    return config.n_seeds * (cell.n_training_states + cell.line_length) * cell.width


def time_training_steps(
    config: SweepConfig, cell: CellConfig, device: torch.device, warmup: int, steps: int
) -> StepTiming:
    """Seconds per full-batch step for this cell at full seeds (warm-up steps not timed)."""
    data = training_data(cell.distribution, device)
    watched = watched_states(cell.line_length, device)
    start = draw_two_layer_start(
        config.run_seed, cell.width, cell.init_scale, config.n_seeds, device
    )
    eta = float(cell.step_size)

    def run(n: int) -> None:
        phase = PhaseData(data.inputs, data.labels, data.weights, n)
        train_schedule(start, [phase], eta, (0, n), watched, TWO_LAYER_RELU)

    run(warmup)
    began = time.perf_counter()
    run(steps)
    seconds = time.perf_counter() - began
    return StepTiming(cell.slug, step_size_units(config, cell), seconds / steps)


def fit_step_cost(timings: Sequence[StepTiming]) -> tuple[float, float]:
    """(a, b) with seconds per step ≈ a·size + b."""
    low, high = min(timings, key=lambda t: t.size), max(timings, key=lambda t: t.size)
    if high.size == low.size:
        mean = sum(t.seconds_per_step for t in timings) / len(timings)
        return mean / high.size, 0.0
    a = (high.seconds_per_step - low.seconds_per_step) / (high.size - low.size)
    return a, low.seconds_per_step - a * low.size


def predict_sweep(
    config: SweepConfig,
    cells: Sequence[CellConfig],
    fit: tuple[float, float],
    timings: Sequence[StepTiming],
    threads: int,
) -> Estimate:
    """Predicted time, memory and disk for the whole sweep."""
    a, b = fit
    seconds = sum(
        config.n_steps * max(0.0, a * step_size_units(config, cell) + b) for cell in cells
    )
    return Estimate(
        config_name=config.name,
        n_cells=len(cells),
        total_steps=config.n_steps * len(cells),
        total_work_units=sum(cell.work_units for cell in cells),
        threads=threads,
        timings=tuple(timings),
        fit=fit,
        predicted_seconds=seconds,
        peak_tensor_bytes=max(
            cell_peak_tensor_bytes(config.n_seeds, c.width, c.n_training_states, c.line_length)
            for c in cells
        ),
        output_bytes=sum(
            cell_output_bytes(config.n_seeds, config.n_steps, c.width, c.line_length) for c in cells
        ),
    )


def describe_estimate(estimate: Estimate) -> list[str]:
    """The lines the estimate command logs."""
    lines = [
        f"{estimate.config_name}: {estimate.n_cells} cells, {estimate.total_steps:,} steps, "
        f"{estimate.total_work_units:.2e} work units, {estimate.threads} thread(s)",
    ]
    lines += [
        f"  timed {t.slug}: {t.seconds_per_step * 1e3:.3f} ms per step (size {t.size:,})"
        for t in estimate.timings
    ]
    lines += [
        f"  predicted wall time: {estimate.predicted_seconds / 3600:.2f} h "
        f"({estimate.predicted_seconds:.0f} s; CPU-minutes ≈ "
        f"{estimate.predicted_seconds * estimate.threads / 60:.1f})",
        f"  peak working memory: about {estimate.peak_tensor_bytes / 1e6:.0f} MB",
        f"  disk for arrays: about {estimate.output_bytes / 1e9:.2f} GB",
    ]
    return lines


def log_estimate(estimate: Estimate) -> None:
    """Log the estimate's lines."""
    for line in describe_estimate(estimate):
        logger.info(line)
