"""
Sweep folders: the container for one config's runs
---------------------------------------------------
A sweep lives at results/<task>/sweeps/<config name>/<sweep key, first 12 hex>/ and holds:
  .lock          the flock target (core/run_folder.sweep_lock)
  sweep.json     the resolved config, keys and ordered cells (written once)
  sweep.toml     the first invocation's config file bytes (written once)
  cells/         one write-once run folder per cell attempt
  invocations/   <stamp>-start.json, <stamp>-end.json and <stamp>.log for every invocation
The container may already exist — a rerun resumes into it — but every file inside is
written once.

- find_or_make_sweep_folder(results_root, task, name, key): the sweep folder, with cells/ and
  invocations/ inside; made if missing.
- save_or_verify_sweep_records(sweep_dir, record, config_bytes): writes sweep.json and
  sweep.toml when missing (each on its own, so a crash between them is repaired by the next
  run); when sweep.json exists it must equal the record byte for byte, else
  SweepRecordMismatch. Call it while holding the sweep lock.
- other_sweep_folders(sweep_dir): the same config's sweep folders under other keys.
- read_sweep_record(sweep_dir): the parsed sweep.json.
- record_invocation_start / record_invocation_end: one new JSON file each; the stamp ties
  them together. try_record_invocation_end logs instead of raising, for error handlers.
- invocation_log_path(sweep_dir, stamp): where this invocation's log goes.
- make_output_folder(results_root, task, kind, name, key, at): a new write-once folder
  results/<task>/<kind>/<name>-<key 12>-<stamp>/ (tables, checks).
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from gm_lab.core.run_folder import (
    create_folder_once,
    find_or_make_folder,
    safe_relative,
    utc_stamp,
    write_file_once,
)
from gm_lab.core.run_identity import canonical_json

logger = logging.getLogger(__name__)

SWEEPS = "sweeps"
CELLS = "cells"
INVOCATIONS = "invocations"
SWEEP_RECORD = "sweep.json"
SWEEP_CONFIG = "sweep.toml"
KEY_LENGTH = 12


class SweepRecordMismatch(RuntimeError):
    """The sweep folder's sweep.json doesn't match what this run would write."""


def find_or_make_sweep_folder(results_root: Path, task: str, name: str, key: str) -> Path:
    """results/<task>/sweeps/<name>/<key 12>/, with cells/ and invocations/ inside."""
    parent = results_root / safe_relative(task) / SWEEPS / safe_relative(name)
    sweep_dir = find_or_make_folder(parent, key[:KEY_LENGTH])
    find_or_make_folder(sweep_dir, CELLS)
    find_or_make_folder(sweep_dir, INVOCATIONS)
    return sweep_dir


def save_or_verify_sweep_records(
    sweep_dir: Path, record: dict[str, Any], config_bytes: bytes
) -> bool:
    """Write the missing records; check an existing sweep.json. True if sweep.json was new."""
    record_bytes = canonical_json(record)
    record_path = sweep_dir / SWEEP_RECORD
    wrote = False
    if record_path.exists():
        if record_path.read_bytes() != record_bytes:
            raise SweepRecordMismatch(
                f"{record_path} does not match this config and code; refusing to mix runs"
            )
    else:
        write_file_once(record_path, record_bytes)
        wrote = True
    if not (sweep_dir / SWEEP_CONFIG).exists():
        write_file_once(sweep_dir / SWEEP_CONFIG, config_bytes)
    return wrote


def read_sweep_record(sweep_dir: Path) -> dict[str, Any]:
    """The parsed sweep.json."""
    return json.loads((sweep_dir / SWEEP_RECORD).read_text(encoding="utf-8"))


def other_sweep_folders(sweep_dir: Path) -> list[Path]:
    """The same config's other sweep folders (other keys), sorted by name."""
    return sorted(p for p in sweep_dir.parent.iterdir() if p.is_dir() and p != sweep_dir)


def record_invocation_start(sweep_dir: Path, at: datetime, details: dict[str, Any]) -> str:
    """Write invocations/<stamp>-start.json; return the stamp."""
    stamp = utc_stamp(at)
    body = {"event": "start", "at": at, **details}
    write_file_once(sweep_dir / INVOCATIONS / f"{stamp}-start.json", canonical_json(body))
    return stamp


def record_invocation_end(
    sweep_dir: Path, stamp: str, at: datetime, details: dict[str, Any]
) -> None:
    """Write invocations/<stamp>-end.json."""
    body = {"event": "end", "at": at, **details}
    write_file_once(sweep_dir / INVOCATIONS / f"{stamp}-end.json", canonical_json(body))


def try_record_invocation_end(
    sweep_dir: Path, stamp: str, at: datetime, details: dict[str, Any]
) -> bool:
    """record_invocation_end for error handlers: logs and returns False instead of raising."""
    try:
        record_invocation_end(sweep_dir, stamp, at, details)
    except Exception:
        logger.exception("could not write the invocation's end record")
        return False
    return True


def invocation_log_path(sweep_dir: Path, stamp: str) -> Path:
    """invocations/<stamp>.log."""
    return sweep_dir / INVOCATIONS / f"{stamp}.log"


def make_output_folder(
    results_root: Path, task: str, kind: str, name: str, key: str, at: datetime
) -> Path:
    """A new write-once folder results/<task>/<kind>/<name>-<key 12>-<stamp>/."""
    parent = results_root / safe_relative(task) / safe_relative(kind)
    return create_folder_once(parent, f"{name}-{key[:KEY_LENGTH]}-{utc_stamp(at)}")
