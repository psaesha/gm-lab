"""Layer 3: the tables flow with its helpers mocked."""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import pytest

from gm_lab.analysis.load_runs import IncompleteSweep
from gm_lab.experiments.coin_line import tables

AT = datetime(2026, 12, 6, 12, tzinfo=UTC)
FOLDER = Path("/nonexistent/tables/smoke-0123456789ab-stamp")
ORDER = (
    "load_sweep",
    "make_report_folder",
    "bind_run_id",
    "log_to_file",
    "save_report_identity",
    "resummarise_sweep",
    "sweep_tables",
    "save_report_files",
)


@contextlib.contextmanager
def _patched() -> Iterator[mock.Mock]:
    manager = mock.Mock()
    manager.sweep_tables.return_value = (b"a\n", b"b\n")
    manager.make_report_folder.return_value = FOLDER
    manager.bind_run_id.return_value = contextlib.nullcontext()
    manager.log_to_file.return_value = contextlib.nullcontext()
    with contextlib.ExitStack() as stack:
        for name in (*ORDER, "record_report_failure"):
            stack.enter_context(mock.patch.object(tables, name, getattr(manager, name)))
        yield manager


def _run() -> Path:
    return tables.run_tables(Path("/nonexistent/sweep"), Path("/nonexistent"), lambda: AT)


def test_load_then_summarise_then_save() -> None:
    with _patched() as manager:
        folder = _run()
    assert [c[0] for c in manager.mock_calls] == list(ORDER)
    assert folder == FOLDER
    manager.bind_run_id.assert_called_once_with(FOLDER.name)
    manager.log_to_file.assert_called_once_with(FOLDER / "run.log")
    files = manager.save_report_files.call_args.args[1]
    assert files == {"by_checkpoint.csv": b"a\n", "by_cell.csv": b"b\n"}


def test_an_incomplete_sweep_creates_no_folder() -> None:
    with _patched() as manager:
        manager.load_sweep.side_effect = IncompleteSweep(["cell0"], [])
        with pytest.raises(IncompleteSweep):
            _run()
    manager.make_report_folder.assert_not_called()


def test_a_failure_while_summarising_marks_the_folder_failed() -> None:
    with _patched() as manager:
        manager.sweep_tables.side_effect = ValueError("bad summary")
        with pytest.raises(ValueError, match="bad summary"):
            _run()
    assert manager.record_report_failure.call_args.args[0] == FOLDER
    manager.save_report_files.assert_not_called()


def test_a_failure_while_saving_marks_the_folder_failed() -> None:
    with _patched() as manager:
        manager.save_report_files.side_effect = OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            _run()
    manager.record_report_failure.assert_called_once()
    assert manager.record_report_failure.call_args.args[0] == FOLDER
