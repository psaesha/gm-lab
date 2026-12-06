"""
The steps of writing a report folder from a finished sweep
----------------------------------------------------------
Tables and published checks read a complete sweep and write their own new folder under
results/coin_line/<kind>/<config name>-<sweep key 12>-<stamp>/. The sweep itself is never
touched.

- make_report_folder(results_root, kind, sweep, at): the new write-once folder.
- RUN_LOG: the folder's log file ("run.log", as in a cell folder), opened by the flow with
  core/logging_setup.log_to_file so a failure's full traceback is kept beside the report.
- save_report_identity(folder, kind, sweep, at): identity.json — what was read (the sweep
  folder, key and the cell folders used), with which code (source hash, git state, versions) —
  then status running.
- resummarise_sweep(sweep): every cell summarised again from its saved arrays.
- save_report_files(folder, files, at): each file written once, then status complete with
  their hashes.
- record_report_failure(folder, at, error): logs the error and marks the folder failed; never
  raises, so the caller re-raises the original error unchanged.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from gm_lab.analysis.load_runs import SweepData
from gm_lab.core.run_folder import (
    mark_run_complete,
    mark_run_running,
    try_mark_run_failed,
    write_file_once,
)
from gm_lab.core.run_identity import canonical_json, library_versions, read_git_state
from gm_lab.core.runtime import repo_root
from gm_lab.core.sweep_folder import make_output_folder
from gm_lab.tasks.coin_line.cell_steps import IDENTITY_FILE, failure_reason
from gm_lab.tasks.coin_line.cell_steps import RUN_LOG as RUN_LOG
from gm_lab.tasks.coin_line.summaries import resummarise_cell
from gm_lab.tasks.coin_line.sweep_steps import TASK, sweep_source

logger = logging.getLogger(__name__)


def make_report_folder(results_root: Path, kind: str, sweep: SweepData, at: datetime) -> Path:
    """results/coin_line/<kind>/<config name>-<sweep key 12>-<stamp>/, made once."""
    record = sweep.record
    return make_output_folder(results_root, TASK, kind, record["name"], record["sweep_key"], at)


def save_report_identity(folder: Path, kind: str, sweep: SweepData, at: datetime) -> None:
    """identity.json (what was read, with which code), then status running."""
    git = read_git_state(repo_root())
    identity: dict[str, Any] = {
        "kind": kind,
        "at": at,
        "sweep": {
            "folder": str(sweep.sweep_dir),
            "name": sweep.record["name"],
            "key": sweep.record["sweep_key"],
            "source_hash_of_sweep": sweep.record["source_hash"],
            "cells_read": [cell.folder.name for cell in sweep.cells],
            "damaged_skipped": [p.name for p in sweep.damaged],
        },
        "source_hash": sweep_source()[0],
        "versions": library_versions(),
        "git": {"commit": git.commit, "dirty": git.dirty, "reason": git.reason},
    }
    write_file_once(folder / IDENTITY_FILE, canonical_json(identity))
    mark_run_running(folder, at)


def resummarise_sweep(sweep: SweepData) -> list[dict[str, Any]]:
    """Every cell's summary, recomputed from its saved arrays with today's code."""
    return [resummarise_cell(cell.entry, cell.arrays, cell.summary) for cell in sweep.cells]


def save_report_files(folder: Path, files: dict[str, bytes], at: datetime) -> None:
    """Write each file once, then mark the folder complete with their hashes."""
    hashes = {name: write_file_once(folder / name, data) for name, data in files.items()}
    mark_run_complete(folder, at, hashes)


def record_report_failure(folder: Path, at: datetime, error: BaseException) -> None:
    """Log the error and mark the report folder failed; never raises."""
    logger.error("report %s failed: %s", folder.name, failure_reason(error), exc_info=error)
    try_mark_run_failed(folder, at, failure_reason(error))
