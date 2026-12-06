"""
Write-once run folders
----------------------
The only code that writes into gm-lab/results/. A run folder is made once and never reused;
each file in it is written once and never changed; a status marker says whether the run is
running, complete or failed. Analysis reads only folders marked complete whose files still
match the hashes recorded at completion.

What it does:
- create_folder_once(parent, name): makes parent/name, failing if it already exists.
- find_or_make_folder(parent, name): a container folder (e.g. a sweep) that may already exist.
- write_file_once(path, data): writes a temp file, fsyncs it, makes it read-only, hard-links it
  to the final name (which fails if the name exists), removes the temp file and fsyncs the
  folder. Returns the SHA-256 of data. A failure at any point leaves no file behind.
- Status moves, each guarded by the current state:
    mark_run_running:  no status yet -> running (written once)
    mark_run_complete: running -> complete, recording each result file's SHA-256
    mark_run_failed:   running -> failed, or no status yet -> failed (a crash right after
                       the folder was made). Complete or failed folders are never changed.
  Anything else raises StatusError. Replacements are atomic and followed by a folder fsync.
- try_mark_run_failed: the same, for error handlers — it logs instead of raising, so the
  original error is never replaced.
- read_status(folder): the status, with state "none" when there is no readable status file
  (a folder in that state is treated as abandoned and never read).
- verify_complete(folder): complete, and every recorded file still has its recorded hash.
- sweep_lock(folder): an exclusive, non-blocking flock on folder/.lock for the duration of a
  with-block; a second holder gets SweepLocked. The OS frees it if the holder dies.
- safe_relative(name): refuses names that could escape the parent (/, \\, .., empty).
- utc_stamp(at): "20261206T120000.123456Z", used in folder names so they sort by time.
"""

import contextlib
import fcntl
import hashlib
import json
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from gm_lab.core.run_identity import canonical_json

logger = logging.getLogger(__name__)

STATUS_FILE = "status.json"
LOCK_FILE = ".lock"
READ_ONLY = 0o444

type RunState = Literal["running", "complete", "failed", "none"]


class StatusError(RuntimeError):
    """A status move that the folder's current state doesn't allow."""


class SweepLocked(RuntimeError):
    """Another process holds this sweep's lock."""


@dataclass(frozen=True)
class RunStatus:
    state: RunState
    at: str | None = None
    reason: str | None = None
    files: Mapping[str, str] = field(default_factory=dict)


def safe_relative(name: str) -> str:
    """Return name if it is a single safe path component, else raise ValueError."""
    if name in ("", ".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"unsafe folder or file name: {name!r}")
    return name


def utc_stamp(at: datetime) -> str:
    """A sortable UTC timestamp with microseconds, for folder names."""
    return at.astimezone(UTC).strftime("%Y%m%dT%H%M%S.%fZ")


def fsync_dir(folder: Path) -> None:
    """Flush a folder's entries to disk, so a new or renamed name survives a power loss."""
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create_folder_once(parent: Path, name: str) -> Path:
    """Make parent/name (and parent if needed); raise FileExistsError if it already exists."""
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / safe_relative(name)
    folder.mkdir()
    fsync_dir(parent)
    return folder


def find_or_make_folder(parent: Path, name: str) -> Path:
    """A container folder that may already exist (a sweep, a cells list)."""
    folder = parent / safe_relative(name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _write_temp(folder: Path, name: str, data: bytes) -> Path:
    temp = folder / f".{name}.tmp-{os.getpid()}"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, READ_ONLY)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


def write_file_once(path: Path, data: bytes) -> str:
    """Write data to path, which must not exist; return its SHA-256."""
    if not isinstance(data, bytes):
        raise TypeError(f"write_file_once needs bytes, got {type(data).__name__}")
    folder = path.parent
    temp = _write_temp(folder, safe_relative(path.name), data)
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    fsync_dir(folder)
    return hashlib.sha256(data).hexdigest()


def _replace_status(folder: Path, status: dict[str, object]) -> None:
    temp = _write_temp(folder, STATUS_FILE, canonical_json(status))
    try:
        os.replace(temp, folder / STATUS_FILE)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    fsync_dir(folder)


def read_status(folder: Path) -> RunStatus:
    """The folder's status; state "none" if the status file is missing or unreadable."""
    try:
        data = json.loads((folder / STATUS_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, UnicodeDecodeError):
        return RunStatus(state="none")
    state = data.get("state") if isinstance(data, dict) else None
    if state not in ("running", "complete", "failed"):
        return RunStatus(state="none")
    files = data.get("files") or {}
    return RunStatus(state=state, at=data.get("at"), reason=data.get("reason"), files=files)


def mark_run_running(folder: Path, at: datetime) -> None:
    """Write the first status, "running"; raises FileExistsError if a status exists."""
    write_file_once(folder / STATUS_FILE, canonical_json({"state": "running", "at": at}))


def mark_run_complete(folder: Path, at: datetime, hashes: Mapping[str, str]) -> None:
    """Move running -> complete, recording each result file's SHA-256."""
    current = read_status(folder).state
    if current != "running":
        raise StatusError(f"{folder.name}: cannot mark complete from {current!r}")
    _replace_status(folder, {"state": "complete", "at": at, "files": dict(hashes)})


def mark_run_failed(folder: Path, at: datetime, reason: str) -> None:
    """Move running -> failed, or record failed when the folder has no status yet."""
    status = {"state": "failed", "at": at, "reason": reason}
    current = read_status(folder).state
    if current == "none" and not (folder / STATUS_FILE).exists():
        write_file_once(folder / STATUS_FILE, canonical_json(status))
    elif current == "running":
        _replace_status(folder, status)
    else:
        raise StatusError(f"{folder.name}: cannot mark failed from {current!r}")


def try_mark_run_failed(folder: Path, at: datetime, reason: str) -> bool:
    """mark_run_failed for error handlers: logs and returns False instead of raising."""
    try:
        mark_run_failed(folder, at, reason)
    except Exception:
        logger.exception("could not record failure", extra={"folder": str(folder)})
        return False
    return True


def verify_complete(folder: Path) -> bool:
    """True when the folder is complete and every recorded file still has its recorded hash."""
    status = read_status(folder)
    if status.state != "complete":
        return False
    for name, expected in status.files.items():
        try:
            actual = hashlib.sha256((folder / safe_relative(name)).read_bytes()).hexdigest()
        except (OSError, ValueError):
            return False
        if actual != expected:
            return False
    return True


@contextlib.contextmanager
def sweep_lock(folder: Path) -> Iterator[None]:
    """Hold an exclusive lock on folder/.lock; raise SweepLocked if another process has it."""
    with open(folder / LOCK_FILE, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SweepLocked(f"another run of {folder} holds its lock") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
