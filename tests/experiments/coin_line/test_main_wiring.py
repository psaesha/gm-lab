"""Layer 3: each main() parses its arguments, sets up logging, calls one flow, maps exit codes."""

from pathlib import Path
from unittest import mock

import pytest

from gm_lab.analysis.load_runs import AmbiguousCell, IncompleteSweep
from gm_lab.core.config_reading import ConfigError
from gm_lab.core.run_folder import SweepLocked
from gm_lab.core.runtime import DeviceUnavailable
from gm_lab.experiments.coin_line import baseline, estimate, published_checks, tables
from gm_lab.tasks.coin_line.command_line import run_command
from gm_lab.tasks.coin_line.game import GameCheckFailed
from gm_lab.tasks.coin_line.sweep_steps import CellFailed


def test_baseline_main_wires_one_flow(tmp_path: Path) -> None:
    with (
        mock.patch.object(baseline, "setup_logging") as logging_setup,
        mock.patch.object(baseline, "load_sweep_config") as load,
        mock.patch.object(baseline, "run_baseline") as flow,
    ):
        code = baseline.main(["--config", "x.toml", "--results", str(tmp_path)])
    assert code == 0
    logging_setup.assert_called_once()
    load.assert_called_once_with(Path("x.toml"))
    assert flow.call_count == 1 and flow.call_args.args[1] == tmp_path


def test_tables_main_wires_one_flow(tmp_path: Path) -> None:
    with (
        mock.patch.object(tables, "setup_logging"),
        mock.patch.object(tables, "run_tables") as flow,
    ):
        code = tables.main(["--sweep", "s", "--results", str(tmp_path)])
    assert code == 0
    assert flow.call_args.args[:2] == (Path("s"), tmp_path)


@pytest.mark.parametrize("outcome", [0, 1, 2])
def test_published_checks_main_exits_with_the_reports_code(tmp_path: Path, outcome: int) -> None:
    with (
        mock.patch.object(published_checks, "setup_logging"),
        mock.patch.object(published_checks, "run_published_checks") as flow,
    ):
        flow.return_value.exit_code = outcome
        code = published_checks.main(["--sweep", "s", "--results", str(tmp_path)])
    assert code == outcome
    assert flow.call_args.args[:2] == (Path("s"), tmp_path)


def test_published_checks_main_could_not_run_on_an_incomplete_sweep(tmp_path: Path) -> None:
    with (
        mock.patch.object(published_checks, "setup_logging"),
        mock.patch.object(published_checks, "run_published_checks") as flow,
    ):
        flow.side_effect = IncompleteSweep(["c0"], [])
        assert published_checks.main(["--sweep", "s", "--results", str(tmp_path)]) == 2


def test_estimate_main_wires_one_flow() -> None:
    with (
        mock.patch.object(estimate, "setup_logging"),
        mock.patch.object(estimate, "load_sweep_config") as load,
        mock.patch.object(estimate, "run_estimate") as flow,
    ):
        assert estimate.main(["--config", "c.toml"]) == 0
    flow.assert_called_once_with(load.return_value)


def test_missing_arguments_exit_with_usage() -> None:
    with pytest.raises(SystemExit) as caught:
        baseline.main([])
    assert caught.value.code == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConfigError("bad key"), 1),
        (GameCheckFailed("c = 0"), 1),
        (CellFailed("cell x failed"), 1),
        (SweepLocked("held"), 2),
        (IncompleteSweep(["c0"], []), 2),
        (AmbiguousCell("two"), 2),
        (DeviceUnavailable("no cuda"), 2),
        (RuntimeError("anything else"), 2),
        (KeyboardInterrupt(), 130),
    ],
)
def test_outcomes_map_to_exit_codes(error: BaseException, code: int) -> None:
    def call() -> None:
        raise error

    assert run_command("demo", call) == code


def test_an_int_result_is_the_exit_code_and_anything_else_is_success() -> None:
    assert run_command("demo", lambda: 1) == 1
    assert run_command("demo", lambda: Path("folder")) == 0
    assert run_command("demo", lambda: True) == 0
