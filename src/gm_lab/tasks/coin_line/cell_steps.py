"""
The steps of running one coin-line cell
---------------------------------------
Helpers for the cell flow (experiments/coin_line/cell.py). Each does one thing.

- SweepContext: what every cell of one invocation shares — the config, the sweep folder and
  key, the source hash, the git state, the environment record and the torch device.
- make_cell_folder(sweep, cell, at): a new write-once attempt folder under the sweep's cells/.
- save_cell_identity(folder, sweep, cell, at): writes identity.json — the cell's settings and
  coin record, the seed scheme and how starts are keyed, the sweep key, source hash, git
  state, versions, device, dtype and threads — and then marks the folder running.
- cell_training_set(cell, device) -> (PhaseData, WatchedStates): the exact training data
  (training_data checks it against A8 first and raises GameCheckFailed) and the watched states.
- draw_cell_start(sweep, cell): every seed's start from its own generator, keyed by
  (run_seed, width, seed index); with paired = false the cell key is added too, so every
  cell draws its own starts (MAIS #19's design).
- train_cell(sweep, cell, start, phase, watched): training with doubling checkpoints.
- save_cell_results(folder, arrays, summary, at): arrays.npz, then summary.json, then the
  status moves to complete with both files' hashes. A crash before the last step leaves the
  folder "running", which no reader trusts.
- record_cell_failure(folder, at, error): logs the error and marks the folder failed with
  "<type>: <message>" ("interrupted" for Ctrl-C). It never raises, so the caller re-raises
  the original error unchanged.
- elapsed_seconds(start, end).
"""

import io
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gm_lab.analysis.load_runs import ARRAYS_FILE, SUMMARY_FILE, cell_folder_name
from gm_lab.core.run_folder import (
    create_folder_once,
    mark_run_complete,
    mark_run_running,
    try_mark_run_failed,
    write_file_once,
)
from gm_lab.core.run_identity import GitState, canonical_json
from gm_lab.core.seeds import SEED_SCHEME
from gm_lab.core.sweep_folder import CELLS
from gm_lab.models.two_layer_relu import TwoLayerWeights, draw_two_layer_start
from gm_lab.tasks.coin_line.game import WatchedStates, training_data, watched_states
from gm_lab.tasks.coin_line.settings import CellConfig, SweepConfig, cell_entry
from gm_lab.training.schedule import PhaseData, doubling_checkpoints
from gm_lab.training.train import TWO_LAYER_RELU, TrainingRecord, train_schedule

logger = logging.getLogger(__name__)

IDENTITY_FILE = "identity.json"
RUN_LOG = "run.log"


@dataclass(frozen=True)
class SweepContext:
    config: SweepConfig
    sweep_dir: Path
    sweep_key: str
    source_hash: str
    git: GitState
    environment: dict[str, object]
    device: torch.device


def start_labels(sweep: SweepContext, cell: CellConfig) -> tuple[str, ...]:
    """The extra seed labels for this cell's starts: none when paired, the cell key if not."""
    return () if sweep.config.paired else (f"cell={cell.key}",)


def make_cell_folder(sweep: SweepContext, cell: CellConfig, at: datetime) -> Path:
    """A new attempt folder cells/<index>-<slug>-<key 8>-<stamp>/."""
    entry = cell_entry(sweep.config, cell)
    return create_folder_once(sweep.sweep_dir / CELLS, cell_folder_name(entry, at))


def save_cell_identity(folder: Path, sweep: SweepContext, cell: CellConfig, at: datetime) -> None:
    """identity.json, written before anything is drawn or trained; then status running."""
    config = sweep.config
    identity: dict[str, Any] = {
        "kind": "coin_line_cell",
        "at": at,
        "sweep": {"name": config.name, "key": sweep.sweep_key, "folder": sweep.sweep_dir.name},
        "cell": cell_entry(config, cell),
        "seeds": {
            "scheme": SEED_SCHEME,
            "run_seed": config.run_seed,
            "n_seeds": config.n_seeds,
            "paired": config.paired,
            "start_labels": [
                "init",
                f"width={cell.width}",
                *start_labels(sweep, cell),
                "seed_index=<i>",
            ],
        },
        "model": {"kind": config.model_kind, "encoding": config.encoding},
        "training": {"n_steps": config.n_steps, "checkpoints": config.checkpoints},
        "dtype": config.dtype,
        "source_hash": sweep.source_hash,
        "git": {"commit": sweep.git.commit, "dirty": sweep.git.dirty, "reason": sweep.git.reason},
        "environment": sweep.environment,
    }
    write_file_once(folder / IDENTITY_FILE, canonical_json(identity))
    mark_run_running(folder, at)


def cell_training_set(cell: CellConfig, device: torch.device) -> tuple[PhaseData, WatchedStates]:
    """The cell's one training phase (exact A8 data, checked) and the states watched."""
    data = training_data(cell.distribution, device)
    return (
        PhaseData(data.inputs, data.labels, data.weights, 0),
        watched_states(cell.line_length, device),
    )


def draw_cell_start(sweep: SweepContext, cell: CellConfig) -> TwoLayerWeights:
    """Every seed's starting weights for this cell (paired or not, per the config)."""
    config = sweep.config
    return draw_two_layer_start(
        config.run_seed,
        cell.width,
        cell.init_scale,
        config.n_seeds,
        sweep.device,
        cell_label=start_labels(sweep, cell),
    )


def train_cell(
    sweep: SweepContext,
    cell: CellConfig,
    start: TwoLayerWeights,
    phase: PhaseData,
    watched: WatchedStates,
) -> TrainingRecord:
    """Train every seed for the config's step count, with doubling checkpoints."""
    n_steps = sweep.config.n_steps
    full = PhaseData(phase.inputs, phase.labels, phase.weights, n_steps)
    checkpoints = doubling_checkpoints(n_steps, (n_steps,))
    return train_schedule(
        start, [full], float(cell.step_size), checkpoints, watched, TWO_LAYER_RELU
    )


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """The arrays as .npz bytes (no pickled objects)."""
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays)
    return buffer.getvalue()


def save_cell_results(
    folder: Path, arrays: dict[str, np.ndarray], summary: dict[str, Any], at: datetime
) -> None:
    """arrays.npz, then summary.json, then status complete with both hashes."""
    hashes = {
        ARRAYS_FILE: write_file_once(folder / ARRAYS_FILE, npz_bytes(arrays)),
        SUMMARY_FILE: write_file_once(folder / SUMMARY_FILE, canonical_json(summary)),
    }
    mark_run_complete(folder, at, hashes)


def failure_reason(error: BaseException) -> str:
    """ "interrupted" for Ctrl-C, else "<type>: <message>"."""
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    return f"{type(error).__name__}: {error}"


def record_cell_failure(folder: Path, at: datetime, error: BaseException) -> None:
    """Log the error and mark the folder failed; never raises."""
    reason = failure_reason(error)
    if isinstance(error, KeyboardInterrupt):
        logger.warning("cell %s interrupted", folder.name)
    else:
        logger.error("cell %s failed: %s", folder.name, reason, exc_info=error)
    try_mark_run_failed(folder, at, reason)


def elapsed_seconds(start: datetime, end: datetime) -> float:
    """Seconds between two clock readings."""
    return (end - start).total_seconds()
