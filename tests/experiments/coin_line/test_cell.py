"""Layer 3: the cell flow with its helpers mocked — order, and failure handling."""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import pytest

from gm_lab.experiments.coin_line import cell as cell_flow
from gm_lab.tasks.coin_line.cell_steps import failure_reason

AT = datetime(2026, 12, 6, 12, tzinfo=UTC)
STEPS = (
    "make_cell_folder",
    "save_cell_identity",
    "cell_training_set",
    "draw_cell_start",
    "train_cell",
    "cell_arrays",
    "summarise_cell",
    "save_cell_results",
)


@contextlib.contextmanager
def _patched() -> Iterator[mock.Mock]:
    manager = mock.Mock()
    manager.cell_training_set.return_value = ("phase", "watched")
    manager.make_cell_folder.return_value = Path("/nonexistent/cell")
    with contextlib.ExitStack() as stack:
        for name in (*STEPS, "record_cell_failure", "cell_entry", "elapsed_seconds"):
            stack.enter_context(mock.patch.object(cell_flow, name, getattr(manager, name)))
        stack.enter_context(
            mock.patch.object(cell_flow, "log_to_file", lambda _p: contextlib.nullcontext())
        )
        stack.enter_context(
            mock.patch.object(cell_flow, "bind_run_id", lambda _i: contextlib.nullcontext())
        )
        yield manager


def _order(manager: mock.Mock) -> list[str]:
    return [c[0] for c in manager.mock_calls if c[0] in (*STEPS, "record_cell_failure")]


def test_steps_run_in_order_and_identity_comes_before_the_starts() -> None:
    with _patched() as manager:
        summary = cell_flow.run_cell(mock.Mock(), mock.Mock(), lambda: AT)
    assert _order(manager) == list(STEPS)
    assert summary is manager.summarise_cell.return_value


def test_a_training_error_marks_the_cell_failed_and_saves_nothing() -> None:
    with _patched() as manager:
        manager.train_cell.side_effect = RuntimeError("non-finite")
        with pytest.raises(RuntimeError, match="non-finite"):
            cell_flow.run_cell(mock.Mock(), mock.Mock(), lambda: AT)
    assert _order(manager)[-1] == "record_cell_failure"
    assert "save_cell_results" not in _order(manager)
    error = manager.record_cell_failure.call_args.args[2]
    assert isinstance(error, RuntimeError)


def test_ctrl_c_marks_the_cell_interrupted_and_re_raises() -> None:
    with _patched() as manager:
        manager.train_cell.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            cell_flow.run_cell(mock.Mock(), mock.Mock(), lambda: AT)
    error = manager.record_cell_failure.call_args.args[2]
    assert failure_reason(error) == "interrupted"


def test_failure_reasons_name_the_error_type() -> None:
    assert failure_reason(ValueError("bad")) == "ValueError: bad"
    assert failure_reason(KeyboardInterrupt()) == "interrupted"
