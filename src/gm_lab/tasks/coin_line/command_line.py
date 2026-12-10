"""
Command-line plumbing for the coin-line experiments
---------------------------------------------------
Every coin-line command's main() parses its arguments with one of the parsers here, sets up
logging, and hands its flow to run_command, which turns the outcome into an exit code:

  0    success
  1    ConfigError, GameCheckFailed, CellFailed (a published-checks DISAGREE also maps to 1,
       through the checks flow's own result)
  2    SweepLocked, IncompleteSweep, AmbiguousCell, DeviceUnavailable, anything else
  130  KeyboardInterrupt (Ctrl-C)

run_command logs one plain line with the outcome. An unexpected error's traceback goes to the
log file of the run that raised it once that run's folder exists (a cell, an invocation, a
tables or checks folder); before that (config, game check, lock, loading a sweep, estimate)
only the one-line message is shown.

- config_arguments(argv, with_results): --config <file> [--results <folder>].
- sweep_arguments(argv): --sweep <folder> [--results <folder>].
- exit_code_for(error) -> int.
- run_command(name, call) -> int: runs call() under a run id "<name>-<stamp>". An int result
  is the exit code (the checks flow returns one); any other result means success (0).
- utc_now(): the real clock, timezone-aware.
"""

import argparse
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from gm_lab.analysis.load_runs import AmbiguousCell, IncompleteSweep
from gm_lab.core.config_reading import ConfigError
from gm_lab.core.logging_setup import bind_run_id
from gm_lab.core.run_folder import SweepLocked, utc_stamp
from gm_lab.core.runtime import DeviceUnavailable, repo_root
from gm_lab.tasks.coin_line.game import GameCheckFailed
from gm_lab.tasks.coin_line.sweep_steps import CellFailed

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_COULD_NOT_RUN = 2
EXIT_INTERRUPTED = 130


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


def default_results() -> Path:
    """gm-lab/results."""
    return repo_root() / "results"


def config_arguments(argv: Sequence[str] | None, with_results: bool) -> argparse.Namespace:
    """--config <file>, and --results <folder> when the command writes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    if with_results:
        parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args(argv)
    if with_results and args.results is None:
        args.results = default_results()
    return args


def sweep_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """--sweep <sweep folder> [--results <folder>]."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.results is None:
        args.results = default_results()
    return args


def exit_code_for(error: BaseException) -> int:
    """The exit code for an error that ended a command."""
    if isinstance(error, KeyboardInterrupt):
        return EXIT_INTERRUPTED
    if isinstance(error, ConfigError | GameCheckFailed | CellFailed):
        return EXIT_FAILED
    if isinstance(error, SweepLocked | IncompleteSweep | AmbiguousCell | DeviceUnavailable):
        return EXIT_COULD_NOT_RUN
    return EXIT_COULD_NOT_RUN


def run_command(name: str, call: Callable[[], object]) -> int:
    """Run a command's flow and return its exit code; logs one outcome line."""
    run_id = f"{name}-{utc_stamp(utc_now())}"
    with bind_run_id(run_id):
        try:
            result = call()
            code = result if isinstance(result, int) and not isinstance(result, bool) else EXIT_OK
        except KeyboardInterrupt:
            logger.warning("%s interrupted; rerun the same command to continue (exit 130)", name)
            return EXIT_INTERRUPTED
        except Exception as error:
            code = exit_code_for(error)
            logger.error("%s stopped: %s: %s (exit %d)", name, type(error).__name__, error, code)
            return code
        logger.info("%s finished (exit %d)", name, code)
        return code
