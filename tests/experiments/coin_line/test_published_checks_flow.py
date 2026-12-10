"""Layer 3: the published-checks flow with its helpers mocked."""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import pytest

from gm_lab.analysis.load_runs import IncompleteSweep
from gm_lab.experiments.coin_line import published_checks

AT = datetime(2026, 12, 6, 12, tzinfo=UTC)
FOLDER = Path("/nonexistent/checks/smoke-0123456789ab-stamp")
ORDER = (
    "load_sweep",
    "make_report_folder",
    "bind_run_id",
    "log_to_file",
    "save_report_identity",
    "run_checks",
    "apply_holm",
    "overall_exit_code",
    "report_files",
    "save_report_files",
    "log_report_summary",
)


@contextlib.contextmanager
def _patched() -> Iterator[mock.Mock]:
    manager = mock.Mock()
    manager.apply_holm.return_value = ["line"]
    manager.overall_exit_code.return_value = 1
    manager.make_report_folder.return_value = FOLDER
    manager.bind_run_id.return_value = contextlib.nullcontext()
    manager.log_to_file.return_value = contextlib.nullcontext()
    with contextlib.ExitStack() as stack:
        for name in (*ORDER, "record_report_failure"):
            stack.enter_context(mock.patch.object(published_checks, name, getattr(manager, name)))
        yield manager


def _run() -> published_checks.CheckReport:
    return published_checks.run_published_checks(
        Path("/nonexistent/sweep"), Path("/nonexistent"), lambda: AT
    )


def test_load_check_adjust_then_save_and_return_the_exit_code() -> None:
    with _patched() as manager:
        report = _run()
    assert [c[0] for c in manager.mock_calls] == list(ORDER)
    assert report.folder == FOLDER
    manager.bind_run_id.assert_called_once_with(FOLDER.name)
    manager.log_to_file.assert_called_once_with(FOLDER / "run.log")
    assert report.results == ("line",) and report.exit_code == 1
    manager.report_files.assert_called_once_with(["line"], 1)


def test_an_incomplete_sweep_creates_no_report_folder() -> None:
    with _patched() as manager:
        manager.load_sweep.side_effect = IncompleteSweep(["cell0"], [])
        with pytest.raises(IncompleteSweep):
            _run()
    manager.run_checks.assert_not_called()
    manager.make_report_folder.assert_not_called()


def test_an_unexpected_failure_while_checking_marks_the_report_failed() -> None:
    with _patched() as manager:
        manager.run_checks.side_effect = KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            _run()
    assert manager.record_report_failure.call_args.args[0] == FOLDER
    manager.save_report_files.assert_not_called()


def test_a_failure_while_saving_marks_the_report_failed() -> None:
    with _patched() as manager:
        manager.save_report_files.side_effect = OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            _run()
    manager.record_report_failure.assert_called_once()
    assert manager.record_report_failure.call_args.args[0] == FOLDER
    manager.log_report_summary.assert_not_called()
