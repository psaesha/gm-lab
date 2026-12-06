"""Layer 1: resuming a sweep on real folders, with a tiny config (6 cells, 4 seeds, 4 steps)."""

import json
import logging
import os
import shutil
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from gm_lab.analysis.load_runs import AmbiguousCell, cell_folder_name, load_sweep
from gm_lab.core.run_folder import SweepLocked, read_status, sweep_lock
from gm_lab.core.sweep_folder import SweepRecordMismatch, find_or_make_sweep_folder
from gm_lab.experiments.coin_line import baseline, cell, tables
from gm_lab.tasks.coin_line.settings import SweepConfig, load_sweep_config, sweep_key
from gm_lab.tasks.coin_line.summaries import expected_cell_shapes
from gm_lab.tasks.coin_line.sweep_steps import TASK, sweep_source

CONFIG = """schema = 1
name = "resume"
description = "{description}"

[seeds]
run_seed = 3
n_seeds = 4
paired = true

[model]
kind = "two_layer_relu"
encoding = "absolute"

[training]
n_steps = 4
checkpoints = "doubling"

[runtime]
device = "cpu"
dtype = "float64"
threads = {threads}

[[grid]]
line_length = [4]
width = [2]
init_scale = [0.3, 1]
step_size = [0.1]
coin = [
  {{ mode = "a8_epsilon", epsilon = 0 }},
  {{ mode = "a8_epsilon", epsilon = "1/2" }},
  {{ mode = "a8_epsilon", epsilon = 1 }},
]
"""


def _config(tmp_path: Path, description: str = "tiny", threads: int = 1) -> SweepConfig:
    path = tmp_path / f"resume-{description}-{threads}.toml"
    path.write_text(CONFIG.format(description=description, threads=threads))
    return load_sweep_config(path)


_TICKS = iter(range(10**12))


def _clock() -> datetime:
    """One clock for the whole module: every reading is a millisecond later, across runs."""
    return datetime(2026, 12, 6, 12, tzinfo=UTC) + timedelta(milliseconds=next(_TICKS))


def _sweep_dir(results: Path, config: SweepConfig) -> Path:
    return find_or_make_sweep_folder(results, TASK, config.name, sweep_key(config, *sweep_source()))


def _files(folder: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


def _cell_states(sweep: Path) -> list[tuple[str, str]]:
    return [(p.name[:4], read_status(p).state) for p in sorted((sweep / "cells").iterdir())]


def _interrupt_on_call(n: int) -> Callable[..., Any]:
    real = cell.train_cell
    calls = {"count": 0}

    def fake(*args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == n:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    return fake


def test_ctrl_c_then_rerun_computes_only_the_rest(tmp_path: Path, results_root: Path) -> None:
    config = _config(tmp_path)
    with (
        mock.patch.object(cell, "train_cell", _interrupt_on_call(3)),
        pytest.raises(KeyboardInterrupt),
    ):
        baseline.run_baseline(config, results_root, _clock)
    sweep = _sweep_dir(results_root, config)
    assert _cell_states(sweep) == [("0000", "complete"), ("0001", "complete"), ("0002", "failed")]
    assert read_status(sorted((sweep / "cells").iterdir())[2]).reason == "interrupted"
    end = next((sweep / "invocations").glob("*-end.json"))
    assert json.loads(end.read_text())["outcome"] == "interrupted"
    kept = {p.name: _files(p) for p in sorted((sweep / "cells").iterdir())[:2]}

    summary = baseline.run_baseline(config, results_root, _clock)
    assert (summary.n_skipped, summary.n_run) == (2, 4)
    states = _cell_states(sweep)
    assert [s for s in states if s[1] == "complete"] == [(f"{i:04d}", "complete") for i in range(6)]
    assert ("0002", "failed") in states
    for name, files in kept.items():
        assert _files(sweep / "cells" / name) == files
    assert len(load_sweep(sweep, expected_cell_shapes).cells) == 6


def test_a_finished_sweep_rerun_changes_nothing(tmp_path: Path, results_root: Path) -> None:
    config = _config(tmp_path)
    baseline.run_baseline(config, results_root, _clock)
    sweep = _sweep_dir(results_root, config)
    cells_before = _files(sweep / "cells")
    record_before = (sweep / "sweep.json").read_bytes()
    summary = baseline.run_baseline(config, results_root, _clock)
    assert summary.n_run == 0
    assert _files(sweep / "cells") == cells_before
    assert (sweep / "sweep.json").read_bytes() == record_before
    assert len(list((sweep / "invocations").glob("*-start.json"))) == 2


def test_a_changed_source_starts_a_new_sweep_and_warns_about_the_unfinished_one(
    tmp_path: Path, results_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(tmp_path)
    with (
        mock.patch.object(cell, "train_cell", _interrupt_on_call(2)),
        pytest.raises(KeyboardInterrupt),
    ):
        baseline.run_baseline(config, results_root, _clock)
    old = _sweep_dir(results_root, config)
    new_source = ("0" * 64, sweep_source()[1])
    with (
        mock.patch.object(baseline, "sweep_source", return_value=new_source),
        caplog.at_level(logging.WARNING),
    ):
        summary = baseline.run_baseline(config, results_root, _clock)
    assert summary.sweep_dir != old and summary.n_run == 6
    assert any(
        "unfinished sweep" in r.getMessage() and str(old) in r.getMessage() for r in caplog.records
    )


def test_a_sweep_record_that_disagrees_is_refused(tmp_path: Path, results_root: Path) -> None:
    config = _config(tmp_path)
    baseline.run_baseline(config, results_root, _clock)
    record = _sweep_dir(results_root, config) / "sweep.json"
    os.chmod(record, 0o644)
    record.write_text(record.read_text().replace('"resume"', '"tampered"', 1))
    with pytest.raises(SweepRecordMismatch):
        baseline.run_baseline(config, results_root, _clock)


def test_a_second_launch_gets_sweep_locked_and_writes_nothing(
    tmp_path: Path, results_root: Path
) -> None:
    config = _config(tmp_path)
    sweep = _sweep_dir(results_root, config)
    with sweep_lock(sweep), pytest.raises(SweepLocked):
        baseline.run_baseline(config, results_root, _clock)
    assert not (sweep / "sweep.json").exists()
    assert list((sweep / "cells").iterdir()) == [] and list((sweep / "invocations").iterdir()) == []


def test_an_empty_sweep_folder_left_by_a_crash_is_completed(
    tmp_path: Path, results_root: Path
) -> None:
    config = _config(tmp_path)
    sweep = _sweep_dir(results_root, config)
    summary = baseline.run_baseline(config, results_root, _clock)
    assert summary.sweep_dir == sweep and summary.n_run == 6
    assert (sweep / "sweep.json").is_file() and (sweep / "sweep.toml").is_file()


def test_abandoned_and_damaged_cells_are_recomputed_into_new_folders(
    tmp_path: Path, results_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(tmp_path)
    baseline.run_baseline(config, results_root, _clock)
    sweep = _sweep_dir(results_root, config)
    entries = json.loads((sweep / "sweep.json").read_text())["cells"]
    abandoned = sweep / "cells" / cell_folder_name(entries[4], datetime(2026, 1, 1, tzinfo=UTC))
    abandoned.mkdir()
    completed = sorted((sweep / "cells").iterdir())
    victim = next(p for p in completed if p.name.startswith("0001-"))
    os.chmod(victim / "arrays.npz", 0o644)
    (victim / "arrays.npz").write_bytes(b"truncated")
    with caplog.at_level(logging.WARNING):
        summary = baseline.run_baseline(config, results_root, _clock)
    assert summary.n_run == 1  # cell 4 still has its verified folder; cell 1 is recomputed
    assert any("damaged" in r.getMessage() for r in caplog.records)
    assert any("abandoned" in r.getMessage() for r in caplog.records)
    data = load_sweep(sweep, expected_cell_shapes)
    assert data.cells[1].folder != victim and data.damaged == (victim,)


def test_two_verified_folders_stop_resume_and_the_loader(
    tmp_path: Path, results_root: Path
) -> None:
    config = _config(tmp_path)
    baseline.run_baseline(config, results_root, _clock)
    sweep = _sweep_dir(results_root, config)
    first = sorted((sweep / "cells").iterdir())[0]
    entry = json.loads((sweep / "sweep.json").read_text())["cells"][0]
    shutil.copytree(
        first, sweep / "cells" / cell_folder_name(entry, datetime(2027, 1, 1, tzinfo=UTC))
    )
    with pytest.raises(AmbiguousCell):
        baseline.run_baseline(config, results_root, _clock)
    with pytest.raises(AmbiguousCell):
        load_sweep(sweep, expected_cell_shapes)


def test_description_and_threads_edits_keep_the_sweep(tmp_path: Path, results_root: Path) -> None:
    first = baseline.run_baseline(_config(tmp_path), results_root, _clock)
    again = baseline.run_baseline(
        _config(tmp_path, description="reworded", threads=2), results_root, _clock
    )
    assert again.sweep_dir == first.sweep_dir and again.n_run == 0


def test_tables_twice_give_identical_bytes_and_a_crash_leaves_a_failed_folder(
    tmp_path: Path, results_root: Path
) -> None:
    config = _config(tmp_path)
    sweep = baseline.run_baseline(config, results_root, _clock).sweep_dir
    sweep_files = _files(sweep)
    one = tables.run_tables(sweep, results_root, _clock)
    two = tables.run_tables(sweep, results_root, _clock)
    assert one != two
    for name in ("by_checkpoint.csv", "by_cell.csv"):
        assert (one / name).read_bytes() == (two / name).read_bytes()

    real_save = tables.save_report_files

    def crash_after_one_file(folder: Path, files: dict[str, bytes], at: datetime) -> None:
        (folder / "by_checkpoint.csv").write_bytes(files["by_checkpoint.csv"])
        raise OSError("disk full")

    with (
        mock.patch.object(tables, "save_report_files", crash_after_one_file),
        pytest.raises(OSError),
    ):
        tables.run_tables(sweep, results_root, _clock)
    crashed = max((results_root / TASK / "tables").iterdir())
    assert read_status(crashed).state == "failed"
    assert _files(sweep) == sweep_files
    assert real_save is not crash_after_one_file
