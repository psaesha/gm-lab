"""
Tables from a finished coin-line sweep
--------------------------------------
Reads a complete sweep and writes two CSV tables into a new folder. Every number is recomputed
from the saved arrays with today's summary code, so a fix to the summaries needs no
retraining. The sweep itself is never touched; running this twice gives two folders with
byte-identical tables.

1. Load the sweep's complete cells; stop with "could not run" if any is missing or ambiguous.
2. Make a new tables folder (the sweep is never touched); from here on every log line carries
   the folder's name and also goes to its run.log, tracebacks included.
3. Save what is being read and with which code, and mark the folder running.
4. Summarise every cell again from its saved arrays, and lay out both tables.
5. Save both tables and mark the folder complete.
6. Return the folder.

On an exception after step 2, the tables folder is marked failed and the error re-raised.

Command:
  uv run python -m gm_lab.experiments.coin_line.tables --sweep <sweep folder> [--results <dir>]

Docs: ./architecture.md
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from gm_lab.analysis.load_runs import load_sweep
from gm_lab.core.logging_setup import bind_run_id, log_to_file, setup_logging
from gm_lab.tasks.coin_line.command_line import run_command, sweep_arguments, utc_now
from gm_lab.tasks.coin_line.report_steps import (
    RUN_LOG,
    make_report_folder,
    record_report_failure,
    resummarise_sweep,
    save_report_files,
    save_report_identity,
)
from gm_lab.tasks.coin_line.summaries import expected_cell_shapes, sweep_tables

KIND = "tables"


def run_tables(sweep_dir: Path, results_root: Path, clock: Callable[[], datetime]) -> Path:
    """Write by_checkpoint.csv and by_cell.csv for a complete sweep; return the new folder."""
    # 1. Load the sweep's complete cells (stops if any is missing or ambiguous).
    sweep = load_sweep(sweep_dir, expected_cell_shapes)
    # 2. Make a new tables folder, and log under its name and into its run.log.
    folder = make_report_folder(results_root, KIND, sweep, clock())
    with bind_run_id(folder.name), log_to_file(folder / RUN_LOG):
        try:
            # 3. Save what is being read and with which code, and mark the folder running.
            save_report_identity(folder, KIND, sweep, clock())
            # 4. Summarise every cell again from its saved arrays, and lay out both tables.
            by_checkpoint, by_cell = sweep_tables(resummarise_sweep(sweep))
            # 5. Save both tables, then mark the folder complete.
            save_report_files(
                folder, {"by_checkpoint.csv": by_checkpoint, "by_cell.csv": by_cell}, clock()
            )
        except BaseException as error:
            # Mark the tables folder failed, then let the error through unchanged.
            record_report_failure(folder, clock(), error)
            raise
    # 6. Return the folder.
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --sweep and --results, set up logging, and write the tables."""
    args = sweep_arguments(argv)
    setup_logging()
    return run_command("tables", lambda: run_tables(args.sweep, args.results, utc_now))


if __name__ == "__main__":
    raise SystemExit(main())
