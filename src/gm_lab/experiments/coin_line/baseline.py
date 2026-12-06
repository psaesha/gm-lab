"""
The coin-line baseline sweep
----------------------------
Trains every cell a config asks for — each a (line length, width, init scale, step size, coin
distribution) setting, every seed at once — into a sweep folder keyed by the config and the
code. Rerunning the same command resumes: finished cells are skipped, nothing is overwritten.

1. List every cell the config asks for, cheapest first.
2. Check the game against MAIS-A8 at every line length and coin setting in the config; stop
   before anything is written if it fails.
3. Pin the thread count and pick the device, so reruns repeat exactly.
4. Find or make this sweep's folder from its key, and warn if an unfinished sweep of the same
   config exists under another key.
5. Take the sweep's lock so a second copy can't run the same cells.
6. Save the sweep's record and config if this is the first run, or check they match if not.
7. Sort the cells into done, damaged and still to run, and log anything left behind by a
   killed run.
8. Record this invocation's start.
9. Run each cell still to run, logging the time left; stop at the first failure.
10. Record how the invocation ended (errors and Ctrl-C re-raise after the record), and return
    the summary.

Command: uv run python -m gm_lab.experiments.coin_line.baseline --config <file> [--results <dir>]

Docs: ./architecture.md
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from gm_lab.analysis.load_runs import sort_cell_folders
from gm_lab.core.logging_setup import bind_run_id, log_to_file, setup_logging
from gm_lab.core.run_folder import sweep_lock
from gm_lab.core.runtime import pick_device, pin_threads
from gm_lab.core.sweep_folder import (
    find_or_make_sweep_folder,
    invocation_log_path,
    record_invocation_start,
    save_or_verify_sweep_records,
)
from gm_lab.experiments.coin_line.cell import run_cell
from gm_lab.tasks.coin_line.command_line import config_arguments, run_command, utc_now
from gm_lab.tasks.coin_line.settings import (
    SweepConfig,
    check_game_for_cells,
    expand_cells,
    load_sweep_config,
    sweep_key,
    sweep_record,
)
from gm_lab.tasks.coin_line.sweep_steps import (
    TASK,
    CellFailed,
    SweepProgress,
    SweepSummary,
    cells_still_to_run,
    finish_invocation,
    invocation_start_details,
    make_sweep_context,
    sweep_run_id,
    sweep_source,
    sweep_summary,
    warn_about_unfinished_sweeps,
)


def run_baseline(
    config: SweepConfig, results_root: Path, clock: Callable[[], datetime]
) -> SweepSummary:
    """Train every cell of the config that isn't already done; see the module docstring."""
    # 1. List every cell the config asks for, cheapest first.
    cells = expand_cells(config)
    # 2. Check the game against MAIS-A8 for every line length and coin setting used.
    check_game_for_cells(cells)
    # 3. Pin the thread count and pick the device, so reruns repeat exactly.
    threads = pin_threads(config.threads)
    device = pick_device(config.device)
    # 4. Find or make this sweep's folder from its key; warn about unfinished older sweeps.
    source_hash, versions = sweep_source()
    key = sweep_key(config, source_hash, versions)
    sweep_dir = find_or_make_sweep_folder(results_root, TASK, config.name, key)
    warn_about_unfinished_sweeps(sweep_dir, source_hash)
    # 5. Take the sweep's lock so a second copy can't run the same cells.
    with sweep_lock(sweep_dir):
        # 6. Save the sweep's record and config the first time, or check they match.
        record = sweep_record(config, source_hash, versions)
        save_or_verify_sweep_records(sweep_dir, record, config.config_bytes)
        # 7. Sort the cells into done and still to run, logging what killed runs left behind.
        to_run = cells_still_to_run(cells, sort_cell_folders(sweep_dir, record["cells"]))
        # 8. Record this invocation's start.
        started = clock()
        stamp = record_invocation_start(
            sweep_dir,
            started,
            invocation_start_details(config, key, len(cells), len(to_run), threads),
        )
        with (
            bind_run_id(sweep_run_id(config, key, stamp)),
            log_to_file(invocation_log_path(sweep_dir, stamp)),
        ):
            # Gather what every cell's identity shares (code, git state, environment, device).
            sweep = make_sweep_context(config, sweep_dir, key, source_hash, threads, device)
            progress = SweepProgress(to_run, started)
            try:
                # 9. Run each cell still to run, logging the time left; stop at the first failure.
                for cell in to_run:
                    try:
                        run_cell(cell, sweep, clock)
                    except Exception as error:
                        raise CellFailed(f"cell {cell.slug} failed: {error}") from error
                    progress.cell_done(cell, clock())
            except BaseException as error:
                # 10. Record how the invocation ended, then re-raise.
                finish_invocation(sweep_dir, stamp, clock(), error, progress)
                raise
            # 10. Record how the invocation ended.
            finish_invocation(sweep_dir, stamp, clock(), None, progress)
    return sweep_summary(sweep_dir, cells, to_run, progress)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --config and --results, set up logging, and run the sweep."""
    args = config_arguments(argv, with_results=True)
    setup_logging()
    return run_command(
        "baseline", lambda: run_baseline(load_sweep_config(args.config), args.results, utc_now)
    )


if __name__ == "__main__":
    raise SystemExit(main())
