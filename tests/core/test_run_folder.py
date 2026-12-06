"""Layer 1: write-once folders and files, guarded status moves and the sweep lock, on real files."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gm_lab.core.run_folder import (
    StatusError,
    SweepLocked,
    create_folder_once,
    find_or_make_folder,
    mark_run_complete,
    mark_run_failed,
    mark_run_running,
    read_status,
    safe_relative,
    sweep_lock,
    try_mark_run_failed,
    utc_stamp,
    verify_complete,
    write_file_once,
)

AT = datetime(2026, 12, 6, 12, 0, 0, 123456, tzinfo=UTC)


def test_making_an_existing_folder_fails_and_keeps_its_files(tmp_path: Path) -> None:
    folder = create_folder_once(tmp_path / "a" / "b", "run-1")
    (folder / "x.txt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        create_folder_once(tmp_path / "a" / "b", "run-1")
    assert (folder / "x.txt").read_bytes() == b"keep"


def test_find_or_make_folder_is_safe_to_repeat(tmp_path: Path) -> None:
    first = find_or_make_folder(tmp_path, "sweep")
    (first / "x").write_bytes(b"1")
    second = find_or_make_folder(tmp_path, "sweep")
    assert first == second and (second / "x").read_bytes() == b"1"


def test_writing_an_existing_file_fails_and_keeps_the_original_bytes(tmp_path: Path) -> None:
    digest = write_file_once(tmp_path / "f.json", b"original")
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        write_file_once(tmp_path / "f.json", b"other")
    assert (tmp_path / "f.json").read_bytes() == b"original"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


@pytest.mark.parametrize("failing_call", ["fsync", "link"])
def test_a_write_that_fails_halfway_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: str
) -> None:
    def explode(*_args: object) -> None:
        raise OSError("disk went away")

    monkeypatch.setattr(os, failing_call, explode)
    with pytest.raises(OSError, match="disk went away"):
        write_file_once(tmp_path / "f.bin", b"data")
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []


def test_written_files_are_read_only(tmp_path: Path) -> None:
    write_file_once(tmp_path / "f.bin", b"data")
    assert (tmp_path / "f.bin").stat().st_mode & 0o222 == 0


def test_running_then_complete_records_the_file_hashes(tmp_path: Path) -> None:
    digest = write_file_once(tmp_path / "arrays.npz", b"data")
    mark_run_running(tmp_path, AT)
    assert read_status(tmp_path).state == "running"
    mark_run_complete(tmp_path, AT, {"arrays.npz": digest})
    status = read_status(tmp_path)
    assert status.state == "complete" and status.files == {"arrays.npz": digest}
    assert verify_complete(tmp_path)


def test_running_then_failed_records_the_reason(tmp_path: Path) -> None:
    mark_run_running(tmp_path, AT)
    mark_run_failed(tmp_path, AT, "interrupted")
    status = read_status(tmp_path)
    assert status.state == "failed" and status.reason == "interrupted"


def test_failed_with_no_status_yet_creates_a_failed_status(tmp_path: Path) -> None:
    mark_run_failed(tmp_path, AT, "crashed before status")
    assert read_status(tmp_path).state == "failed"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("complete", "failed"),
        ("failed", "complete"),
        ("complete", "complete"),
        ("none", "complete"),
    ],
)
def test_illegal_status_moves_raise(tmp_path: Path, first: str, second: str) -> None:
    if first != "none":
        mark_run_running(tmp_path, AT)
    if first == "complete":
        mark_run_complete(tmp_path, AT, {})
    elif first == "failed":
        mark_run_failed(tmp_path, AT, "x")
    before = (tmp_path / "status.json").read_bytes() if first != "none" else None
    with pytest.raises(StatusError):
        if second == "complete":
            mark_run_complete(tmp_path, AT, {})
        else:
            mark_run_failed(tmp_path, AT, "y")
    if before is not None:
        assert (tmp_path / "status.json").read_bytes() == before


def test_marking_running_twice_raises(tmp_path: Path) -> None:
    mark_run_running(tmp_path, AT)
    with pytest.raises(FileExistsError):
        mark_run_running(tmp_path, AT)


def test_a_folder_without_status_reads_as_none(tmp_path: Path) -> None:
    assert read_status(tmp_path).state == "none"
    (tmp_path / "status.json").write_text("{not json")
    assert read_status(tmp_path).state == "none"


def test_an_altered_file_fails_verification(tmp_path: Path) -> None:
    digest = write_file_once(tmp_path / "arrays.npz", b"data")
    mark_run_running(tmp_path, AT)
    mark_run_complete(tmp_path, AT, {"arrays.npz": digest})
    os.chmod(tmp_path / "arrays.npz", 0o644)
    (tmp_path / "arrays.npz").write_bytes(b"dat")
    assert not verify_complete(tmp_path)
    (tmp_path / "arrays.npz").unlink()
    assert not verify_complete(tmp_path)


def test_verification_needs_complete_status(tmp_path: Path) -> None:
    mark_run_running(tmp_path, AT)
    assert not verify_complete(tmp_path)


def test_try_mark_failed_never_raises_and_says_whether_it_worked(tmp_path: Path) -> None:
    mark_run_running(tmp_path, AT)
    mark_run_complete(tmp_path, AT, {})
    assert try_mark_run_failed(tmp_path, AT, "late") is False
    assert read_status(tmp_path).state == "complete"
    other = tmp_path / "other"
    other.mkdir()
    assert try_mark_run_failed(other, AT, "boom") is True


def test_status_file_is_readable_json(tmp_path: Path) -> None:
    mark_run_running(tmp_path, AT)
    data = json.loads((tmp_path / "status.json").read_text())
    assert data["state"] == "running" and data["at"] == "2026-12-06T12:00:00.123456+00:00"


def test_utc_stamp_has_microseconds() -> None:
    assert utc_stamp(AT) == "20261206T120000.123456Z"


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "/abs", "a\\b", "x/../y"])
def test_unsafe_names_are_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="name"):
        safe_relative(bad)


def test_safe_names_pass() -> None:
    assert safe_relative("0001-L4-m2-eps0-ab12cd34-x") == "0001-L4-m2-eps0-ab12cd34-x"


def test_a_second_taker_fails_while_the_lock_is_held(tmp_path: Path) -> None:
    with sweep_lock(tmp_path), pytest.raises(SweepLocked), sweep_lock(tmp_path):
        pass
    with sweep_lock(tmp_path):
        pass
    assert (tmp_path / ".lock").read_bytes() == b""


def test_the_lock_is_released_when_its_holder_is_killed(tmp_path: Path) -> None:
    code = (
        "import sys, time\nfrom pathlib import Path\n"
        "from gm_lab.core.run_folder import sweep_lock\n"
        "with sweep_lock(Path(sys.argv[1])):\n    print('held', flush=True); time.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(SweepLocked), sweep_lock(tmp_path):
            pass
    finally:
        holder.kill()
        holder.wait()
    deadline = time.monotonic() + 5
    while True:
        try:
            with sweep_lock(tmp_path):
                break
        except SweepLocked:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
