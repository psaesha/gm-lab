"""Layer 3: the baseline flow with its helpers mocked — order, stopping, and the end record."""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from gm_lab.core.run_folder import SweepLocked
from gm_lab.experiments.coin_line import baseline
from gm_lab.tasks.coin_line.game import GameCheckFailed
from gm_lab.tasks.coin_line.sweep_steps import CellFailed

AT = datetime(2026, 12, 6, 12, tzinfo=UTC)
CELLS = [SimpleNamespace(slug=f"c{i}", work_units=10) for i in range(3)]
ORDER = (
    "expand_cells",
    "check_game_for_cells",
    "pin_threads",
    "find_or_make_sweep_folder",
    "sweep_lock",
    "save_or_verify_sweep_records",
    "sort_cell_folders",
    "record_invocation_start",
    "run_cell",
    "finish_invocation",
)


@contextlib.contextmanager
def _patched(to_run: list[SimpleNamespace] = CELLS) -> Iterator[mock.Mock]:
    manager = mock.Mock()
    manager.expand_cells.return_value = CELLS
    manager.sweep_source.return_value = ("hash", {})
    manager.sweep_record.return_value = {"cells": []}
    manager.cells_still_to_run.return_value = to_run
    manager.find_or_make_sweep_folder.return_value = Path("/nonexistent/sweep")
    manager.sweep_lock.return_value = contextlib.nullcontext()
    names = (
        *ORDER, "pick_device", "sweep_source", "sweep_key", "warn_about_unfinished_sweeps",
        "sweep_record", "cells_still_to_run", "invocation_start_details", "make_sweep_context",
        "invocation_log_path", "sweep_run_id",
    )  # fmt: skip
    with contextlib.ExitStack() as stack:
        for name in names:
            stack.enter_context(mock.patch.object(baseline, name, getattr(manager, name)))
        stack.enter_context(
            mock.patch.object(baseline, "log_to_file", lambda _p: contextlib.nullcontext())
        )
        stack.enter_context(
            mock.patch.object(baseline, "bind_run_id", lambda _i: contextlib.nullcontext())
        )
        stack.enter_context(
            mock.patch("gm_lab.tasks.coin_line.sweep_steps.log_time_left", manager.log_time_left)
        )
        yield manager


def _order(manager: mock.Mock) -> list[str]:
    seen: list[str] = []
    for call in manager.mock_calls:
        name = call[0].split(".")[0]
        if name in ORDER and (not seen or seen[-1] != name):
            seen.append(name)
    return seen


def _run() -> baseline.SweepSummary:
    return baseline.run_baseline(mock.Mock(), Path("/nonexistent"), lambda: AT)


def test_steps_run_in_the_documented_order() -> None:
    with _patched() as manager:
        summary = _run()
    assert _order(manager) == list(ORDER)
    assert manager.run_cell.call_count == 3
    assert (summary.n_cells, summary.n_skipped, summary.n_run) == (3, 0, 3)
    assert manager.finish_invocation.call_args.args[3] is None


def test_a_failed_game_check_creates_no_folder() -> None:
    with _patched() as manager:
        manager.check_game_for_cells.side_effect = GameCheckFailed("cell 0")
        with pytest.raises(GameCheckFailed):
            _run()
    manager.find_or_make_sweep_folder.assert_not_called()


def test_it_stops_at_the_first_failed_cell_and_names_it() -> None:
    with _patched() as manager:
        manager.run_cell.side_effect = [None, RuntimeError("boom"), None]
        with pytest.raises(CellFailed, match="cell c1 failed: boom"):
            _run()
    assert manager.run_cell.call_count == 2
    error = manager.finish_invocation.call_args.args[3]
    assert isinstance(error, CellFailed)


def test_the_end_record_is_written_on_interrupt() -> None:
    with _patched() as manager:
        manager.run_cell.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            _run()
    assert isinstance(manager.finish_invocation.call_args.args[3], KeyboardInterrupt)


def test_a_held_lock_runs_no_cell() -> None:
    with _patched() as manager:
        manager.sweep_lock.side_effect = SweepLocked("held")
        with pytest.raises(SweepLocked):
            _run()
    manager.run_cell.assert_not_called()
    manager.save_or_verify_sweep_records.assert_not_called()
    manager.record_invocation_start.assert_not_called()


def test_when_every_cell_is_done_no_cell_runs() -> None:
    with _patched(to_run=[]) as manager:
        summary = _run()
    manager.run_cell.assert_not_called()
    assert (summary.n_cells, summary.n_skipped, summary.n_run) == (3, 3, 0)


def test_time_left_is_logged_after_every_cell() -> None:
    with _patched() as manager:
        _run()
    done = [c.args[0] for c in manager.log_time_left.call_args_list]
    assert done == [10, 20, 30]
