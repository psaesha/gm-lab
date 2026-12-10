"""Layer 1: the loader reads only verified complete cells, on real folders."""

import io
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gm_lab.analysis.load_runs import (
    AmbiguousCell,
    CellArraysInvalid,
    IncompleteSweep,
    cell_folder_name,
    find_unfinished_sweeps,
    load_sweep,
    sort_cell_folders,
)
from gm_lab.core.run_folder import (
    create_folder_once,
    mark_run_complete,
    mark_run_failed,
    mark_run_running,
    write_file_once,
)
from gm_lab.core.run_identity import canonical_json
from gm_lab.core.sweep_folder import find_or_make_sweep_folder, save_or_verify_sweep_records

AT = datetime(2026, 12, 6, 12, tzinfo=UTC)
SHAPES = {"x": ((2, 3), "float64"), "n": ((4,), "int64")}


def _expected(_entry: dict[str, Any]) -> dict[str, tuple[tuple[int, ...], str]]:
    return SHAPES


def _npz(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)  # type: ignore[arg-type]
    return buffer.getvalue()


def _good_arrays() -> bytes:
    return _npz(x=np.ones((2, 3)), n=np.arange(4, dtype=np.int64))


def _sweep(root: Path, key: str = "a" * 64, n_cells: int = 2) -> tuple[Path, list[dict[str, Any]]]:
    sweep = find_or_make_sweep_folder(root, "coin_line", "demo", key)
    entries = [{"index": i, "slug": f"cell{i}", "cell_key": f"{i}" * 64} for i in range(n_cells)]
    save_or_verify_sweep_records(
        sweep, {"name": "demo", "sweep_key": key, "source_hash": "h" * 64, "cells": entries}, b""
    )
    return sweep, entries


def _attempt(
    sweep: Path, entry: dict[str, Any], state: str, offset: int = 0, arrays: bytes | None = None
) -> Path:
    at = AT + timedelta(seconds=offset)
    folder = create_folder_once(sweep / "cells", cell_folder_name(entry, at))
    if state == "none":
        return folder
    mark_run_running(folder, at)
    if state == "failed":
        mark_run_failed(folder, at, "RuntimeError: boom")
    elif state == "complete":
        hashes = {
            "arrays.npz": write_file_once(folder / "arrays.npz", arrays or _good_arrays()),
            "summary.json": write_file_once(
                folder / "summary.json", canonical_json({"cell": entry["slug"]})
            ),
        }
        mark_run_complete(folder, at, hashes)
    return folder


def _damage(path: Path) -> None:
    os.chmod(path, 0o644)
    path.write_bytes(path.read_bytes()[:-10])


def test_complete_sweep_loads_every_cell(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path)
    for entry in entries:
        _attempt(sweep, entry, "complete")
    data = load_sweep(sweep, _expected)
    assert [c.entry["slug"] for c in data.cells] == ["cell0", "cell1"]
    assert data.cells[0].arrays["n"].tolist() == [0, 1, 2, 3]
    assert data.cells[1].summary == {"cell": "cell1"}


def test_running_failed_and_abandoned_cells_are_listed_and_never_loaded(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=3)
    _attempt(sweep, entries[0], "running")
    _attempt(sweep, entries[1], "failed")
    _attempt(sweep, entries[2], "none")
    folders = sort_cell_folders(sweep, entries)
    assert [len(f.abandoned) for f in folders] == [1, 0, 1]
    assert [len(f.failed) for f in folders] == [0, 1, 0]
    with pytest.raises(IncompleteSweep) as caught:
        load_sweep(sweep, _expected)
    assert caught.value.missing == ("cell0", "cell1", "cell2")


def test_a_truncated_arrays_file_is_refused_by_hash(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=1)
    folder = _attempt(sweep, entries[0], "complete")
    _damage(folder / "arrays.npz")
    with pytest.raises(IncompleteSweep) as caught:
        load_sweep(sweep, _expected)
    assert caught.value.damaged == (folder,)


def test_a_damaged_folder_beside_a_verified_one_is_listed_not_fatal(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=1)
    damaged = _attempt(sweep, entries[0], "complete", offset=0)
    _damage(damaged / "summary.json")
    good = _attempt(sweep, entries[0], "complete", offset=1)
    data = load_sweep(sweep, _expected)
    assert data.cells[0].folder == good and data.damaged == (damaged,)


def test_wrong_shapes_are_refused(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=1)
    _attempt(
        sweep,
        entries[0],
        "complete",
        arrays=_npz(x=np.ones((3, 2)), n=np.arange(4, dtype=np.int64)),
    )
    with pytest.raises(CellArraysInvalid, match="x is float64"):
        load_sweep(sweep, _expected)


def test_wrong_dtype_and_extra_arrays_are_refused(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=2)
    _attempt(
        sweep,
        entries[0],
        "complete",
        arrays=_npz(x=np.ones((2, 3)), n=np.arange(4, dtype=np.int32)),
    )
    _attempt(sweep, entries[1], "complete")
    with pytest.raises(CellArraysInvalid, match="n is int32"):
        load_sweep(sweep, _expected)
    sweep2, entries2 = _sweep(tmp_path / "other", n_cells=1)
    extra = _npz(x=np.ones((2, 3)), n=np.arange(4, dtype=np.int64), y=np.ones(1))
    _attempt(sweep2, entries2[0], "complete", arrays=extra)
    with pytest.raises(CellArraysInvalid, match="differ from the expected"):
        load_sweep(sweep2, _expected)


def test_a_planted_object_array_is_refused(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=1)
    planted = _npz(x=np.array([{"a": 1}, None], dtype=object), n=np.arange(4, dtype=np.int64))
    _attempt(sweep, entries[0], "complete", arrays=planted)
    with pytest.raises(CellArraysInvalid, match="can't be read"):
        load_sweep(sweep, _expected)


def test_two_verified_folders_for_one_cell_are_ambiguous(tmp_path: Path) -> None:
    sweep, entries = _sweep(tmp_path, n_cells=1)
    first = _attempt(sweep, entries[0], "complete")
    copy = sweep / "cells" / cell_folder_name(entries[0], AT + timedelta(hours=1))
    shutil.copytree(first, copy)
    with pytest.raises(AmbiguousCell, match=f"{first.name}.*{copy.name}"):
        load_sweep(sweep, _expected)


def test_unfinished_sweeps_under_other_keys_are_found(tmp_path: Path) -> None:
    current, _ = _sweep(tmp_path, key="a" * 64, n_cells=1)
    finished, done_entries = _sweep(tmp_path, key="b" * 64, n_cells=1)
    _attempt(finished, done_entries[0], "complete")
    unfinished, _ = _sweep(tmp_path, key="c" * 64, n_cells=1)
    empty = find_or_make_sweep_folder(tmp_path, "coin_line", "demo", "d" * 64)
    found = find_unfinished_sweeps(current)
    assert found == [(unfinished, "h" * 64), (empty, "unknown (no sweep.json)")]
    assert json.loads((finished / "sweep.json").read_text())["sweep_key"] == "b" * 64
