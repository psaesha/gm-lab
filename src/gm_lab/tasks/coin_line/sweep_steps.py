"""
The steps of running a coin-line sweep
--------------------------------------
Helpers for the baseline flow (experiments/coin_line/baseline.py). Each does one thing.

- TASK = "coin_line": the results sub-folder.
- CellFailed: a cell raised; the message names the cell, and the original error is chained.
- SweepSummary(sweep_dir, n_cells, n_skipped, n_run): what an invocation did.
- sweep_source() -> (source_hash, versions): the code and library versions that, with the
  result-affecting config, make the sweep key.
- warn_about_unfinished_sweeps(sweep_dir, source_hash): one warning per sweep of the same
  config under another key that still has cells to run, naming it and its source hash.
- make_sweep_context(config, sweep_dir, key, source_hash, threads, device): the shared record
  every cell's identity draws on (git state and environment are read here, once).
- cells_still_to_run(cells, sorted_folders): the cells without a verified folder, in order.
  It raises AmbiguousCell for a cell with two verified folders, and logs every damaged,
  abandoned or failed folder it leaves behind (never reads or touches them).
- invocation_start_details(...): what invocations/<stamp>-start.json holds.
- SweepProgress(to_run, started): counts the cells run; cell_done(cell, now) logs the time
  left, from work units.
- sweep_summary(sweep_dir, cells, to_run, progress) -> SweepSummary.
- finish_invocation(sweep_dir, stamp, at, error, progress): writes
  invocations/<stamp>-end.json (outcome complete / failed / interrupted, cells run, reason)
  and logs one plain line. With an error it never raises, so the original error propagates.
- sweep_run_id(config, key, stamp): "<name>-<key 12>-<stamp>", stamped on every log line.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from gm_lab.analysis.load_runs import CellFolders, done_folder, find_unfinished_sweeps
from gm_lab.core.progress import estimate_time_left
from gm_lab.core.run_identity import (
    collect_environment,
    hash_source_tree,
    library_versions,
    read_git_state,
)
from gm_lab.core.runtime import package_root, repo_root
from gm_lab.core.sweep_folder import KEY_LENGTH, record_invocation_end, try_record_invocation_end
from gm_lab.tasks.coin_line.cell_steps import SweepContext, failure_reason
from gm_lab.tasks.coin_line.settings import CellConfig, SweepConfig

logger = logging.getLogger(__name__)

TASK = "coin_line"


class CellFailed(RuntimeError):
    """A cell of the sweep raised; the sweep stops there."""


@dataclass(frozen=True)
class SweepSummary:
    sweep_dir: Path
    n_cells: int
    n_skipped: int
    n_run: int


def sweep_source() -> tuple[str, dict[str, str]]:
    """The source hash of the gm_lab package and the library versions."""
    return hash_source_tree(package_root()), library_versions()


def warn_about_unfinished_sweeps(sweep_dir: Path, source_hash: str) -> None:
    """Warn about the same config's unfinished sweeps under other keys."""
    for other, other_hash in find_unfinished_sweeps(sweep_dir):
        logger.warning(
            "an unfinished sweep of this config exists under another key: %s "
            "(its source hash %s, now %s); starting a new sweep, the old one is left as is",
            other,
            other_hash[:KEY_LENGTH],
            source_hash[:KEY_LENGTH],
        )


def make_sweep_context(
    config: SweepConfig,
    sweep_dir: Path,
    key: str,
    source_hash: str,
    threads: int,
    device: torch.device,
) -> SweepContext:
    """The record every cell of this invocation shares."""
    return SweepContext(
        config=config,
        sweep_dir=sweep_dir,
        sweep_key=key,
        source_hash=source_hash,
        git=read_git_state(repo_root()),
        environment=collect_environment(device.type, threads),
        device=device,
    )


def cells_still_to_run(
    cells: Sequence[CellConfig], sorted_folders: Sequence[CellFolders]
) -> list[CellConfig]:
    """Cells without a verified folder, in order; logs what earlier runs left behind."""
    to_run: list[CellConfig] = []
    for cell, folders in zip(cells, sorted_folders, strict=True):
        for kind, paths in (
            ("damaged (hash mismatch; recomputing)", folders.damaged),
            ("abandoned (killed while running)", folders.abandoned),
            ("failed earlier", folders.failed),
        ):
            for path in paths:
                logger.warning("cell %s: folder %s is %s", cell.slug, path.name, kind)
        if done_folder(folders) is None:
            to_run.append(cell)
    return to_run


def invocation_start_details(
    config: SweepConfig, key: str, n_cells: int, n_to_run: int, threads: int
) -> dict[str, Any]:
    """What invocations/<stamp>-start.json records."""
    return {
        "config_name": config.name,
        "description": config.description,
        "sweep_key": key,
        "n_cells": n_cells,
        "n_to_run": n_to_run,
        "threads": threads,
    }


@dataclass
class SweepProgress:
    """How far this invocation has got through its cells."""

    to_run: Sequence[CellConfig]
    started: datetime
    n_run: int = 0
    done_work: int = 0

    def cell_done(self, cell: CellConfig, now: datetime) -> None:
        """Count a finished cell and log the time left."""
        self.n_run += 1
        self.done_work += cell.work_units
        total = sum(c.work_units for c in self.to_run)
        log_time_left(self.done_work, total, self.started, now)


def sweep_summary(
    sweep_dir: Path,
    cells: Sequence[CellConfig],
    to_run: Sequence[CellConfig],
    progress: SweepProgress,
) -> SweepSummary:
    """What this invocation did."""
    return SweepSummary(sweep_dir, len(cells), len(cells) - len(to_run), progress.n_run)


def finish_invocation(
    sweep_dir: Path,
    stamp: str,
    at: datetime,
    error: BaseException | None,
    progress: SweepProgress,
) -> None:
    """Write the end record and log how the invocation ended."""
    n_run, n_to_run = progress.n_run, len(progress.to_run)
    if error is None:
        record_invocation_end(sweep_dir, stamp, at, {"outcome": "complete", "cells_run": n_run})
        logger.info("sweep complete: ran %d cell(s) of %d still to run", n_run, n_to_run)
        return
    interrupted = isinstance(error, KeyboardInterrupt)
    details = {
        "outcome": "interrupted" if interrupted else "failed",
        "cells_run": n_run,
        "reason": failure_reason(error),
    }
    try_record_invocation_end(sweep_dir, stamp, at, details)
    if interrupted:
        logger.warning(
            "interrupted after %d of %d cells; rerun the same command to continue", n_run, n_to_run
        )
    else:
        logger.error("sweep stopped after %d of %d cells: %s", n_run, n_to_run, details["reason"])


def sweep_run_id(config: SweepConfig, key: str, stamp: str) -> str:
    """ "<config name>-<key 12>-<stamp>"."""
    return f"{config.name}-{key[:KEY_LENGTH]}-{stamp}"


def log_time_left(done_work: int, total_work: int, started: datetime, now: datetime) -> None:
    """One progress line: work done and the time left, from work units."""
    elapsed = (now - started).total_seconds()
    left = estimate_time_left(done_work, total_work, elapsed)
    logger.info(
        "%.1f%% of the work done in %.0f s; about %.0f s left",
        100 * done_work / total_work if total_work else 100.0,
        elapsed,
        left,
    )
