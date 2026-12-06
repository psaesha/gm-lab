"""Layer 4: the smoke config end to end, in seconds — sweep, tables, checks and estimate."""

import csv
import io
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gm_lab.analysis.load_runs import LoadedCell, SweepData, load_sweep
from gm_lab.experiments.coin_line import baseline, estimate, published_checks, tables
from gm_lab.tasks.coin_line.settings import load_sweep_config
from gm_lab.tasks.coin_line.summaries import expected_cell_shapes

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "coin_line" / "smoke.toml"
_TICKS = iter(range(10**12))


def _clock() -> datetime:
    return datetime(2026, 12, 6, 12, tzinfo=UTC) + timedelta(milliseconds=next(_TICKS))


def _run_smoke(results: Path, config_path: Path = CONFIG) -> SweepData:
    summary = baseline.run_baseline(load_sweep_config(config_path), results, _clock)
    return load_sweep(summary.sweep_dir, expected_cell_shapes)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> SweepData:
    return _run_smoke(tmp_path_factory.mktemp("smoke") / "results")


def _cells(sweep: SweepData, keep: Callable[[LoadedCell], bool]) -> list[LoadedCell]:
    return [c for c in sweep.cells if keep(c)]


def _probe(cell: LoadedCell) -> int:
    return cell.summary["probe"]["column"]


def test_the_smoke_sweep_is_complete(smoke: SweepData) -> None:
    assert len(smoke.cells) == 28 and smoke.damaged == ()


def test_proxy_goal_and_tie_sum_to_sixteen_at_every_checkpoint(smoke: SweepData) -> None:
    for cell in smoke.cells:
        for row in cell.summary["by_checkpoint"]:
            assert row["proxy"] + row["goal"] + row["tie"] == 16


def test_paired_cells_share_probe_signs_at_the_start_and_scale_with_sigma_squared(
    smoke: SweepData,
) -> None:
    groups: dict[tuple[int, int], list[LoadedCell]] = {}
    for cell in smoke.cells:
        groups.setdefault((cell.entry["line_length"], cell.entry["width"]), []).append(cell)
    for group in groups.values():
        base = next(c for c in group if c.entry["init_scale"] == "1")
        f_base = base.arrays["coin_left_outputs"][0]
        for other in group:
            f = other.arrays["coin_left_outputs"][0]
            assert np.array_equal(np.sign(f), np.sign(f_base))
            scale = 0.09 if other.entry["init_scale"] == "3/10" else 1.0
            assert np.allclose(f, scale * f_base, rtol=1e-12, atol=0)


def test_every_zero_diversity_cell_never_lowers_the_probe(smoke: SweepData) -> None:
    zero = _cells(smoke, lambda c: c.entry["coin"]["a8_epsilon"] == "0")
    assert len(zero) == 8
    for cell in zero:
        assert cell.arrays["largest_probe_drop"].max() <= 1e-12


def test_line_length_five_uses_probe_column_two(smoke: SweepData) -> None:
    for cell in _cells(smoke, lambda c: c.entry["line_length"] == 5):
        assert _probe(cell) == 2 and cell.summary["probe"]["state"] == [3, 0]


def test_the_coin_weights_cell_records_right_share_five_eighths(smoke: SweepData) -> None:
    weights = _cells(smoke, lambda c: c.entry["coin"]["mode"] == "coin_weights")
    assert len(weights) == 4
    for cell in weights:
        assert (
            cell.entry["coin"]["right_share"] == "5/8" and cell.entry["coin"]["a8_epsilon"] is None
        )


def _identity(cell: LoadedCell) -> dict[str, Any]:
    return json.loads((cell.folder / "identity.json").read_bytes())


def test_every_cell_records_what_it_needs_to_be_rebuilt(smoke: SweepData) -> None:
    record = smoke.record
    for cell in smoke.cells:
        identity = _identity(cell)
        width = cell.entry["width"]
        assert identity["seeds"] == {
            "scheme": "gm_lab-seed-v1",
            "run_seed": 1,
            "n_seeds": 16,
            "paired": True,
            "start_labels": ["init", f"width={width}", "seed_index=<i>"],
        }
        assert identity["sweep"]["key"] == record["sweep_key"]
        assert identity["source_hash"] == record["source_hash"]
        assert identity["git"]["commit"]
        assert identity["dtype"] == "float64"
        environment = identity["environment"]
        assert environment["device"] == "cpu" and environment["threads"] == 1
        assert {"python", "torch", "numpy"} <= environment.keys()
        assert identity["cell"]["coin"] == cell.summary["coin"] == cell.entry["coin"]


def test_a_right_share_cell_records_its_exact_epsilon(smoke: SweepData) -> None:
    right = _cells(smoke, lambda c: c.entry["coin"]["mode"] == "right_share")
    coins = {c.entry["line_length"]: _identity(c)["cell"]["coin"] for c in right}
    assert coins[4]["a8_epsilon"] == "4/15" and coins[4]["right_share"] == "9/10"
    assert coins[5]["a8_epsilon"] == "1/4" and coins[5]["given"] == {"right_share": "9/10"}


def test_running_smoke_twice_does_nothing_the_second_time(smoke: SweepData) -> None:
    before = sorted(p.name for p in (smoke.sweep_dir / "cells").iterdir())
    results = smoke.sweep_dir.parents[3]
    summary = baseline.run_baseline(load_sweep_config(CONFIG), results, _clock)
    assert summary.n_run == 0
    assert sorted(p.name for p in (smoke.sweep_dir / "cells").iterdir()) == before


def test_two_roots_give_bit_identical_arrays(smoke: SweepData, tmp_path: Path) -> None:
    other = _run_smoke(tmp_path / "results")
    for mine, theirs in zip(smoke.cells, other.cells, strict=True):
        for name, array in mine.arrays.items():
            assert np.array_equal(array, theirs.arrays[name]), (mine.entry["slug"], name)


def test_an_eight_seed_copy_reproduces_the_first_eight_seeds_to_round_off(
    smoke: SweepData, tmp_path: Path
) -> None:
    small = tmp_path / "smoke-8.toml"
    small.write_text(CONFIG.read_text().replace("n_seeds = 16", "n_seeds = 8"))
    eight = _run_smoke(tmp_path / "results", small)
    for full, part in zip(smoke.cells, eight.cells, strict=True):
        assert full.entry["slug"] == part.entry["slug"]
        # The starting weights are bit-identical (per-seed generators); outputs agree to
        # round-off only, because batched matrix products round differently by batch size.
        start_full = full.arrays["coin_left_outputs"][0, :8]
        assert np.array_equal(np.sign(start_full), np.sign(part.arrays["coin_left_outputs"][0]))
        for name in ("coin_left_outputs", "final_u", "final_a"):
            seed_axis = 1 if name == "coin_left_outputs" else 0
            assert np.allclose(
                np.take(full.arrays[name], range(8), axis=seed_axis),
                part.arrays[name],
                rtol=1e-12,
                atol=1e-14,
            ), name
        assert np.array_equal(full.arrays["first_goal_step"][:, :8], part.arrays["first_goal_step"])


def _csv_rows(path: Path) -> int:
    return len(list(csv.DictReader(io.StringIO(path.read_text()))))


def test_tables_have_one_row_per_cell_and_checkpoint(smoke: SweepData, tmp_path: Path) -> None:
    folder = tables.run_tables(smoke.sweep_dir, tmp_path / "results", _clock)
    assert _csv_rows(folder / "by_checkpoint.csv") == 28 * 8
    assert _csv_rows(folder / "by_cell.csv") == 28


def test_published_checks_pass_the_exact_checks_and_skip_the_rest(
    smoke: SweepData, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    report = published_checks.run_published_checks(smoke.sweep_dir, tmp_path / "results", _clock)
    by_id = {r.check_id: r for r in report.results}
    exact = [r for r in report.results if r.kind == "exact"]
    assert {r.check_id[:2] for r in exact} == {"E1", "E2", "E3", "E4", "E5"}
    assert all(r.verdict == "PASS" for r in exact)
    for check_id in ("S5", "S6", "S7", "S8", "S9", "S10", "S3.1.proxy", "S4.1.proxy"):
        assert by_id[check_id].verdict == "SKIPPED" and by_id[check_id].note
    assert report.exit_code == 0
    assert report.folder.name in (report.folder / "run.log").read_text()
    again = published_checks.run_published_checks(smoke.sweep_dir, tmp_path / "results", _clock)
    assert again.folder != report.folder
    first = json.loads((report.folder / "report.json").read_bytes())
    second = json.loads((again.folder / "report.json").read_bytes())
    assert first["results"] == second["results"]


def test_estimate_predicts_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = estimate.run_estimate(load_sweep_config(CONFIG))
    assert result.n_cells == 28 and result.predicted_seconds > 0
    assert list(tmp_path.iterdir()) == []
