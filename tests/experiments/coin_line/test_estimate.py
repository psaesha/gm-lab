"""Layers 2–3: the estimate's arithmetic, and the estimate flow (which never writes)."""

from pathlib import Path
from unittest import mock

import pytest

from gm_lab.experiments.coin_line import estimate as estimate_flow
from gm_lab.tasks.coin_line.estimates import (
    StepTiming,
    describe_estimate,
    fit_step_cost,
    predict_sweep,
    step_size_units,
)
from gm_lab.tasks.coin_line.run_costs import cell_output_bytes
from gm_lab.tasks.coin_line.settings import expand_cells, load_sweep_config

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "coin_line" / "smoke.toml"


def test_fit_passes_through_two_timings() -> None:
    a, b = fit_step_cost([StepTiming("x", 100, 0.003), StepTiming("y", 300, 0.007)])
    assert a == pytest.approx(2e-5) and b == pytest.approx(0.001)


def test_one_size_fits_through_the_origin() -> None:
    assert fit_step_cost([StepTiming("x", 100, 0.002), StepTiming("x", 100, 0.004)]) == (3e-5, 0.0)


def test_prediction_sums_steps_times_cost_over_cells() -> None:
    config = load_sweep_config(CONFIG)
    cells = expand_cells(config)
    estimate = predict_sweep(config, cells, (1e-6, 0.0), [], threads=1)
    expected = sum(config.n_steps * 1e-6 * step_size_units(config, c) for c in cells)
    assert estimate.predicted_seconds == pytest.approx(expected)
    assert estimate.n_cells == 28 and estimate.total_steps == 28 * 64
    assert estimate.output_bytes == sum(
        cell_output_bytes(16, 64, c.width, c.line_length) for c in cells
    )
    assert any("predicted wall time" in line for line in describe_estimate(estimate))


def test_a_negative_intercept_never_predicts_negative_time() -> None:
    config = load_sweep_config(CONFIG)
    estimate = predict_sweep(config, expand_cells(config), (0.0, -1.0), [], threads=1)
    assert estimate.predicted_seconds == 0.0


def test_the_flow_times_the_cheapest_and_heaviest_cells_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_sweep_config(CONFIG)
    cells = expand_cells(config)
    timing = StepTiming("x", 1, 1e-3)
    with mock.patch.object(estimate_flow, "time_training_steps", return_value=timing) as timed:
        result = estimate_flow.run_estimate(config)
    assert [c.args[1].slug for c in timed.call_args_list] == [cells[0].slug, cells[-1].slug]
    assert result.n_cells == 28
    assert list(tmp_path.iterdir()) == []
