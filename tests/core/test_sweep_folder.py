"""Layer 1: sweep containers, their write-once records and invocation files, on real files."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gm_lab.core.sweep_folder import (
    SweepRecordMismatch,
    find_or_make_sweep_folder,
    make_output_folder,
    other_sweep_folders,
    read_sweep_record,
    record_invocation_end,
    record_invocation_start,
    save_or_verify_sweep_records,
    try_record_invocation_end,
)

KEY = "f" * 64
FIXED_START = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)


def test_sweep_folder_is_found_again_with_its_subfolders(tmp_path: Path) -> None:
    first = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", KEY)
    again = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", KEY)
    assert first == again == tmp_path / "coin_line" / "sweeps" / "smoke" / KEY[:12]
    assert (first / "cells").is_dir() and (first / "invocations").is_dir()


def test_unsafe_names_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        find_or_make_sweep_folder(tmp_path, "coin_line", "..", KEY)


def test_records_are_written_once_then_verified(tmp_path: Path) -> None:
    sweep = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", KEY)
    assert save_or_verify_sweep_records(sweep, {"a": 1}, b"name = 'smoke'\n") is True
    before = (sweep / "sweep.json").read_bytes(), (sweep / "sweep.toml").read_bytes()
    assert save_or_verify_sweep_records(sweep, {"a": 1}, b"different description\n") is False
    assert ((sweep / "sweep.json").read_bytes(), (sweep / "sweep.toml").read_bytes()) == before
    assert read_sweep_record(sweep) == {"a": 1}
    with pytest.raises(SweepRecordMismatch):
        save_or_verify_sweep_records(sweep, {"a": 2}, b"")


def test_a_missing_config_copy_is_repaired(tmp_path: Path) -> None:
    sweep = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", KEY)
    save_or_verify_sweep_records(sweep, {"a": 1}, b"x")
    (sweep / "sweep.toml").unlink()
    save_or_verify_sweep_records(sweep, {"a": 1}, b"y")
    assert (sweep / "sweep.toml").read_bytes() == b"y"


def test_invocation_records_are_new_files(tmp_path: Path) -> None:
    sweep = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", KEY)
    stamp = record_invocation_start(sweep, FIXED_START, {"n_cells": 3})
    record_invocation_end(sweep, stamp, FIXED_START, {"outcome": "complete"})
    assert sorted(p.name for p in (sweep / "invocations").iterdir()) == [
        f"{stamp}-end.json",
        f"{stamp}-start.json",
    ]
    with pytest.raises(FileExistsError):
        record_invocation_end(sweep, stamp, FIXED_START, {"outcome": "again"})
    assert try_record_invocation_end(sweep, stamp, FIXED_START, {"outcome": "again"}) is False


def test_other_sweep_folders_lists_only_siblings(tmp_path: Path) -> None:
    one = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", "a" * 64)
    two = find_or_make_sweep_folder(tmp_path, "coin_line", "smoke", "b" * 64)
    find_or_make_sweep_folder(tmp_path, "coin_line", "other", "c" * 64)
    assert other_sweep_folders(one) == [two]


def test_output_folders_are_made_once(tmp_path: Path) -> None:
    made = make_output_folder(tmp_path, "coin_line", "tables", "smoke", KEY, FIXED_START)
    assert made.parent == tmp_path / "coin_line" / "tables"
    assert made.name.startswith(f"smoke-{KEY[:12]}-")
    with pytest.raises(FileExistsError):
        make_output_folder(tmp_path, "coin_line", "tables", "smoke", KEY, FIXED_START)
    later = make_output_folder(
        tmp_path, "coin_line", "tables", "smoke", KEY, FIXED_START + timedelta(microseconds=1)
    )
    assert later != made
