"""
Check a finished coin-line sweep against the published MAIS results
-------------------------------------------------------------------
Reads a complete sweep and compares it with MAIS #16, #19 and #25, writing a report into a new
folder. It never changes a published value, a tolerance, the code or the sweep: a DISAGREE is
reported to the user, never resolved by editing either side.

1. Load the sweep's complete cells; stop with "could not run" if any is missing, damaged or
   duplicated.
2. Make a new report folder (the sweep is never touched); from here on every log line carries
   the folder's name and also goes to its run.log, so a check that raises keeps its traceback.
3. Save what is being read and with which code, and mark the folder running.
4. Run the exact checks (#19's analytic tables, #16's first step, #25 per unit and along each
   run), then the statistical checks against #19 wherever the sweep has the cells, skipping
   the rest with a reason.
5. Adjust the statistical checks together for multiple comparisons, and decide the outcome.
6. Save the report and mark the folder complete.
7. Log the verdict counts and every DISAGREE or ERROR line, and return the report.

On an exception after step 2, the report folder is marked failed and the error re-raised.
Exit codes: 0 no DISAGREE and no ERROR; 1 a DISAGREE; 2 could not run, or a check raised.

Command:
  uv run python -m gm_lab.experiments.coin_line.published_checks --sweep <sweep folder>

Docs: ./architecture.md
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from gm_lab.analysis.load_runs import load_sweep
from gm_lab.core.logging_setup import bind_run_id, log_to_file, setup_logging
from gm_lab.tasks.coin_line.checks import (
    CheckResult,
    apply_holm,
    log_report_summary,
    overall_exit_code,
    report_files,
    run_checks,
)
from gm_lab.tasks.coin_line.command_line import run_command, sweep_arguments, utc_now
from gm_lab.tasks.coin_line.report_steps import (
    RUN_LOG,
    make_report_folder,
    record_report_failure,
    save_report_files,
    save_report_identity,
)
from gm_lab.tasks.coin_line.summaries import expected_cell_shapes

KIND = "checks"


@dataclass(frozen=True)
class CheckReport:
    folder: Path
    results: tuple[CheckResult, ...]
    exit_code: int


def run_published_checks(
    sweep_dir: Path, results_root: Path, clock: Callable[[], datetime]
) -> CheckReport:
    """Compare a complete sweep with the published results; write a new report folder."""
    # 1. Load the sweep's complete cells (stops if any is missing, damaged or duplicated).
    sweep = load_sweep(sweep_dir, expected_cell_shapes)
    # 2. Make a new report folder, and log under its name and into its run.log.
    folder = make_report_folder(results_root, KIND, sweep, clock())
    with bind_run_id(folder.name), log_to_file(folder / RUN_LOG):
        try:
            # 3. Save what is being read and with which code, and mark the folder running.
            save_report_identity(folder, KIND, sweep, clock())
            # 4. Run the exact, statistical and informational checks (skipping, with a reason,
            #    whatever the sweep can't supply; a check that raises becomes an ERROR line).
            results = run_checks(sweep)
            # 5. Adjust the statistical checks together for multiple comparisons; decide the
            #    outcome.
            results = apply_holm(results)
            exit_code = overall_exit_code(results)
            # 6. Save the report, then mark the folder complete.
            save_report_files(folder, report_files(results, exit_code), clock())
        except BaseException as error:
            # Mark the report folder failed, then let the error through unchanged.
            record_report_failure(folder, clock(), error)
            raise
        # 7. Log the verdict counts and every DISAGREE or ERROR line.
        log_report_summary(folder, results, exit_code)
    return CheckReport(folder, tuple(results), exit_code)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --sweep and --results, set up logging, run the checks; exit with their code."""
    args = sweep_arguments(argv)
    setup_logging()
    return run_command(
        "published_checks",
        lambda: run_published_checks(args.sweep, args.results, utc_now).exit_code,
    )


if __name__ == "__main__":
    raise SystemExit(main())
