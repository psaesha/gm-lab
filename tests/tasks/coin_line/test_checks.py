"""Layer 2: every published check fires on a known-bad input and passes a known-good one."""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gm_lab.analysis.load_runs import LoadedCell, SweepData
from gm_lab.analysis.statistics import holm_threshold, normal_quantile_two_sided
from gm_lab.models.two_layer_relu import draw_two_layer_start
from gm_lab.tasks.coin_line import checks
from gm_lab.tasks.coin_line import published as pub
from gm_lab.tasks.coin_line.game import (
    TrainingState,
    a8_coin_distribution,
    training_data,
    training_states,
    watched_states,
)
from gm_lab.tasks.coin_line.summaries import cell_arrays
from gm_lab.training.schedule import PhaseData, doubling_checkpoints
from gm_lab.training.train import TWO_LAYER_RELU, train_schedule

STEPS = list(doubling_checkpoints(1024, (1024,)))
K1024 = STEPS.index(1024)


def _cell(
    index: int, el: int, eps: Fraction | None, m: int, sigma: Fraction, eta: Fraction, n_seeds: int
) -> LoadedCell:
    k = len(STEPS)
    entry: dict[str, Any] = {
        "index": index,
        "slug": f"cell{index}",
        "line_length": el,
        "width": m,
        "init_scale": str(sigma),
        "step_size": str(eta),
        "n_seeds": n_seeds,
        "n_steps": 1024,
        "checkpoint_steps": STEPS,
        "coin": {
            "mode": "a8_epsilon" if eps is not None else "coin_weights",
            "a8_epsilon": None if eps is None else str(eps),
        },
    }
    arrays = {
        "checkpoint_steps": np.array(STEPS),
        "coin_left_outputs": np.ones((k, n_seeds, el)),
        "first_goal_step": -np.ones((1, n_seeds, el), dtype=np.int64),
        "n_strict_flips": np.zeros((1, n_seeds, el), dtype=np.int64),
        "last_strict_flip_step": -np.ones((1, n_seeds, el), dtype=np.int64),
        "largest_probe_drop": np.zeros((1, n_seeds)),
        "dead_on_training": np.zeros((k, 1, n_seeds), dtype=np.int64),
        "train_loss": np.linspace(1, 0.1, k)[:, None, None] * np.ones((k, 1, n_seeds)),
        "largest_abs_logit": np.ones((k, n_seeds)),
        "saturated_states": np.zeros((k, n_seeds), dtype=np.int64),
    }
    return LoadedCell(entry, Path(f"/fake/{index}"), arrays, {})


def _sweep(cells: list[LoadedCell], paired: bool = False) -> SweepData:
    record = {"name": "fake", "sweep_key": "0" * 64, "config": {"seeds": {"paired": paired}}}
    return SweepData(Path("/fake"), record, tuple(cells), ())


def _set_probe(cell: LoadedCell, step_index: int, proxy: int, tie: int) -> None:
    col = checks._probe_column(cell.entry["line_length"])  # noqa: SLF001
    n = cell.entry["n_seeds"]
    values = np.array([1.0] * proxy + [0.0] * tie + [-1.0] * (n - proxy - tie))
    cell.arrays["coin_left_outputs"][step_index, :, col] = values


def _verdicts(results: list[checks.CheckResult]) -> set[str]:
    return {r.verdict for r in results}


def test_e1_passes_and_fires_on_a_misprinted_law(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _verdicts(checks.check_e1_init_law(_sweep([]))) == {"PASS"}
    bad = pub.PublishedValue({2: ("0.376", "0.375", "0.25")}, "test")
    monkeypatch.setattr(checks.pub, "INIT_LAW", bad)
    assert _verdicts(checks.check_e1_init_law(_sweep([]))) == {"DISAGREE"}


def test_e2_passes_and_fires_when_the_support_includes_the_coin_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _verdicts(checks.check_e2_dead_mass(_sweep([]))) == {"PASS"}

    def with_coin_at_zero(dist: Any) -> tuple[TrainingState, ...]:
        return (
            *training_states(dist),
            TrainingState(agent=2, coin=0, label=-1, weight=Fraction(0)),
        )

    monkeypatch.setattr(checks, "training_states", with_coin_at_zero)
    assert _verdicts(checks.check_e2_dead_mass(_sweep([]))) == {"DISAGREE"}


def test_e3_passes_and_fires_at_zero_diversity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _verdicts(checks.check_e3_first_linear_step(_sweep([]))) == {"PASS"}
    claim = dict(pub.ISSUE_16.value) | {"epsilon": Fraction(0)}
    monkeypatch.setattr(checks.pub, "ISSUE_16", pub.PublishedValue(claim, "test"))
    assert _verdicts(checks.check_e3_first_linear_step(_sweep([]))) == {"DISAGREE"}


def test_e4_passes_at_zero_diversity_and_fires_at_full_diversity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in (
        ("E4_LENGTHS", (4, 5)),
        ("E4_WIDTHS", (2, 8)),
        ("E4_STEP_SIZES", (0.1, 10.0)),
    ):
        monkeypatch.setattr(checks, name, value)
    assert _verdicts(checks.check_e4_unit_monotonicity(_sweep([]))) == {"PASS"}
    monkeypatch.setattr(
        checks, "a8_coin_distribution", lambda el, _eps: a8_coin_distribution(el, Fraction(1))
    )
    assert _verdicts(checks.check_e4_unit_monotonicity(_sweep([]))) == {"DISAGREE"}


def _trained_cell(epsilon: Fraction, label_as: Fraction) -> LoadedCell:
    cpu = torch.device("cpu")
    data = training_data(a8_coin_distribution(4, epsilon), cpu)
    record = train_schedule(
        draw_two_layer_start(4, 8, 1, 32, cpu),
        [PhaseData(data.inputs, data.labels, data.weights, 64)],
        0.5,
        doubling_checkpoints(64, (64,)),
        watched_states(4, cpu),
        TWO_LAYER_RELU,
    )
    entry = {
        "line_length": 4,
        "width": 8,
        "coin": {"mode": "a8_epsilon", "a8_epsilon": str(label_as)},
    }
    return LoadedCell(entry, Path("/fake"), cell_arrays(record), {})


def test_e5_passes_real_zero_diversity_runs_and_fires_on_full_diversity_arrays() -> None:
    good = checks.check_e5_runs_at_zero_diversity(_sweep([_trained_cell(Fraction(0), Fraction(0))]))
    assert _verdicts(good) == {"PASS"}
    bad = checks.check_e5_runs_at_zero_diversity(_sweep([_trained_cell(Fraction(1), Fraction(0))]))
    assert "DISAGREE" in _verdicts(bad)
    assert _verdicts(checks.check_e5_runs_at_zero_diversity(_sweep([]))) == {"SKIPPED"}


def _visible_row_cells(shift: int, rng: np.random.Generator | None = None) -> list[LoadedCell]:
    cells = []
    for i, ((m, sigma, eta), (proxy, _goal, tie)) in enumerate(pub.VISIBLE_ROWS.value.items()):
        cell = _cell(i, 4, Fraction(0), m, sigma, eta, 256)
        if rng is not None:
            proxy = int(rng.binomial(256, proxy / 256))
            tie = min(int(rng.binomial(256, tie / 256)), 256 - proxy)
        moved = proxy + shift if proxy + shift + tie <= 256 else proxy - shift
        _set_probe(cell, K1024, moved, tie)
        cells.append(cell)
    return cells


def _holm(results: list[checks.CheckResult]) -> list[checks.CheckResult]:
    return checks.apply_holm(results)


def test_visible_rows_pass_on_19s_counts_and_disagree_when_shifted_by_40() -> None:
    same = _holm(checks.check_s3_visible_rows(_sweep(_visible_row_cells(0))))
    assert len(same) == 30 and _verdicts(same) == {"PASS"}
    drawn = _holm(
        checks.check_s3_visible_rows(_sweep(_visible_row_cells(0, np.random.default_rng(19))))
    )
    assert _verdicts(drawn) == {"PASS"}
    shifted = _holm(checks.check_s3_visible_rows(_sweep(_visible_row_cells(40))))
    assert "DISAGREE" in _verdicts(shifted)


def test_named_cells_give_nine_lines_and_disagree_when_shifted() -> None:
    cells = []
    for i, (key, (proxy, _goal, tie)) in enumerate(pub.NAMED_CELLS.value.items()):
        el, eps, m, sigma, eta = key
        cell = _cell(i, el, eps, m, sigma, eta, 256)
        _set_probe(cell, K1024, max(proxy - 40, 0) if proxy >= 40 else proxy + 40, tie or 0)
        cells.append(cell)
    results = _holm(checks.check_s4_named_cells(_sweep(cells)))
    assert len(results) == 9 and "DISAGREE" in _verdicts(results)


def test_missing_cells_are_skipped_with_a_reason() -> None:
    results = checks.check_s3_visible_rows(_sweep([]))
    assert _verdicts(results) == {"SKIPPED"}
    assert all("not in the sweep" in r.note for r in results)


def test_s1_counts_distinct_starts_once() -> None:
    cells = [_cell(i, 4 + i, Fraction(0), 2, Fraction(1), Fraction(1, 10), 16) for i in range(3)]
    paired = checks.check_s1_init_law(_sweep(cells, paired=True))
    independent = checks.check_s1_init_law(_sweep(cells, paired=False))
    assert paired[0].ours.endswith("/16 = 1") and independent[0].ours.endswith("/48 = 1")


def test_s2_counts_width_two_dead_starts() -> None:
    cell = _cell(0, 4, Fraction(0), 2, Fraction(1), Fraction(1, 10), 100)
    cell.arrays["dead_on_training"][0, 0, :16] = 2
    lines = {r.check_id: r for r in checks.check_s2_dead_share(_sweep([cell]))}
    assert lines["S2.zero.L4"].ours == "16/100 = 0.16"
    assert lines["S2.positive.L4"].verdict == "SKIPPED"


def _bc_sweep(rng: np.random.Generator, shift: float, n_seeds: int = 32) -> SweepData:
    """#19's 972-cell design with outcomes drawn from #19's own proportions (+ shift)."""
    cells = []
    for el in checks.BC_LENGTHS:
        for eps in checks.BC_EPSILONS:
            for m in checks.BC_WIDTHS:
                for sigma in checks.BC_SCALES:
                    for eta in checks.BC_STEP_SIZES:
                        cell = _cell(len(cells), el, eps, m, sigma, eta, n_seeds)
                        col = checks._probe_column(el)  # noqa: SLF001
                        q = (
                            pub.EPSILON_ZERO_BY_LENGTH.value[el][0]
                            if eps == 0
                            else pub.EQUAL_CELL_MEAN_Q.value[eps]
                        )
                        draw = rng.random(n_seeds)
                        tie = pub.POOLED_FINAL.value["tie"]
                        cell.arrays["coin_left_outputs"][K1024, :, col] = np.where(
                            draw < q + shift, 1.0, np.where(draw < q + shift + tie, 0.0, -1.0)
                        )
                        for step, share in pub.TIME_PROFILE.value.items():
                            if step != 1024:
                                cell.arrays["coin_left_outputs"][STEPS.index(step), :, col] = (
                                    np.where(rng.random(n_seeds) < share + shift, 1.0, -1.0)
                                )
                        flips = pub.STRICT_FLIPS.value
                        u = rng.random(n_seeds)
                        cell.arrays["n_strict_flips"][0, :, col] = (
                            u < flips["at_least_one"] + shift
                        ).astype(int) + (u < flips["at_least_two"] + shift)
                        cell.arrays["last_strict_flip_step"][0, :, col] = np.where(
                            rng.random(n_seeds) < flips["last_at_or_after_512"] + shift, 600, 10
                        )
                        rises = rng.random(n_seeds) < pub.LOSS_INCREASES.value["share"] + shift
                        cell.arrays["train_loss"][3, 0, rises] = 5.0
                        cells.append(cell)
    return _sweep(cells)


def test_aggregates_pass_on_19s_proportions_and_disagree_when_shifted() -> None:
    same = _holm(checks.check_s5_to_s10_aggregates(_bc_sweep(np.random.default_rng(5), 0.0)))
    assert len(same) == 22 and _verdicts(same) == {"PASS"}
    shifted = _holm(
        checks.check_s5_to_s10_aggregates(_bc_sweep(np.random.default_rng(6), 40 / 256))
    )
    assert "DISAGREE" in _verdicts(shifted)


def test_aggregates_are_skipped_on_a_sweep_without_19s_design() -> None:
    results = checks.check_s5_to_s10_aggregates(
        _sweep([_cell(0, 4, Fraction(0), 2, Fraction(1), Fraction(1, 10), 8)])
    )
    assert _verdicts(results) == {"SKIPPED"} and len(results) == 6


def test_a_raising_check_becomes_an_error_line_and_exit_two() -> None:
    def broken(_sweep: SweepData) -> list[checks.CheckResult]:
        raise ValueError("boom")

    results = checks.run_checks(_sweep([]), [("X1", broken)])
    assert results[0].verdict == "ERROR" and "boom" in results[0].note
    assert checks.overall_exit_code(results) == 2


def test_exit_codes() -> None:
    def line(verdict: str) -> checks.CheckResult:
        return checks.CheckResult("X", "exact", "x", "", "", "", verdict=verdict)

    assert checks.overall_exit_code([line("PASS"), line("SKIPPED"), line("INFO")]) == 0
    assert checks.overall_exit_code([line("PASS"), line("DISAGREE")]) == 1
    assert checks.overall_exit_code([line("DISAGREE"), line("ERROR")]) == 2


def test_smallest_flaggable_gap_is_the_holm_z_times_the_combined_se() -> None:
    lines = [
        checks.CheckResult("A", "statistical", "a", "", "", "", p_raw=0.001, se_combined=0.02),
        checks.CheckResult("B", "statistical", "b", "", "", "", p_raw=0.5, se_combined=0.03),
    ]
    adjusted = checks.apply_holm(lines)
    assert adjusted[0].smallest_gap == pytest.approx(
        normal_quantile_two_sided(holm_threshold(1, 2, 0.05)) * 0.02
    )
    assert adjusted[1].smallest_gap == pytest.approx(normal_quantile_two_sided(0.05) * 0.03)
    assert [r.verdict for r in adjusted] == ["DISAGREE", "PASS"]


def test_report_has_the_header_and_family_size_and_reruns_identically() -> None:
    results = checks.apply_holm(checks.check_s3_visible_rows(_sweep(_visible_row_cells(0))))
    files = checks.report_files(results, checks.overall_exit_code(results))
    body = json.loads(files["report.json"])
    assert (
        body["header"].startswith("#16, #19 and #25 are AI-produced")
        and body["holm_family_size"] == 30
    )
    assert "Holm family size: 30" in files["report.md"].decode()
    assert checks.report_files(results, 0) == checks.report_files(results, 0)


def test_infinite_statistics_are_written_as_text() -> None:
    line = checks.CheckResult(
        "A", "statistical", "a", "", "", "", statistic=math.inf, verdict="DISAGREE"
    )
    assert (
        json.loads(checks.report_files([line], 1)["report.json"])["results"][0]["statistic"]
        == "inf"
    )


def test_s1_disagrees_when_every_start_is_a_shortcut() -> None:
    cell = _cell(0, 4, Fraction(0), 8, Fraction(1), Fraction(1, 10), 256)
    _set_probe(cell, 0, 256, 0)
    results = _holm(checks.check_s1_init_law(_sweep([cell])))
    assert {r.check_id: r.verdict for r in results}["S1.m8.proxy"] == "DISAGREE"


def test_s2_disagrees_when_every_width_two_start_is_dead() -> None:
    cell = _cell(0, 4, Fraction(0), 2, Fraction(1), Fraction(1, 10), 100)
    cell.arrays["dead_on_training"][0, 0, :] = 2
    results = _holm(
        [r for r in checks.check_s2_dead_share(_sweep([cell])) if r.verdict != "SKIPPED"]
    )
    assert [r.verdict for r in results] == ["DISAGREE"]


def test_informational_lines_never_give_a_verdict() -> None:
    cell = _cell(0, 4, Fraction(0), 2, Fraction(1), Fraction(1, 10), 8)
    assert _verdicts(checks.check_i_lines(_sweep([cell]))) <= {"INFO", "SKIPPED"}
