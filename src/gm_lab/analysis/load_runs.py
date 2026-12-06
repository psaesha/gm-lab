"""
Loading a sweep's finished cells — and nothing else
----------------------------------------------------
Every reader of results goes through here, so a crashed, running, damaged or duplicated run
is never read as data (experiments invariant 1).

A cell attempt's folder is cells/<index:04d>-<slug>-<cell key 8 hex>-<stamp>/. Per cell listed in
sweep.json, sort_cell_folders puts every attempt into one bucket:
  verified   complete, and every recorded file still has its recorded SHA-256
  damaged    complete, but a file no longer matches its hash (never read, never edited)
  abandoned  status "running" or no status at all (a killed run)
  failed     status "failed"
A cell is done when it has exactly one verified folder. Two or more verified folders can't be
made by the code (each attempt is a new folder and a done cell is skipped); they mean folders
were copied by hand, so done_folder raises AmbiguousCell naming them.

- cell_folder_name(entry, at) / cell_folder_prefix(entry): the naming rule above.
- sort_cell_folders(sweep_dir, entries) -> tuple[CellFolders, ...], in sweep.json order.
- done_folder(folders) -> Path | None: the one verified folder; AmbiguousCell for two or more.
- load_sweep(sweep_dir, expected_shapes) -> SweepData: every cell's verified folder, its arrays
  (np.load with allow_pickle=False; names, shapes and dtypes must equal expected_shapes(entry),
  else CellArraysInvalid) and its summary.json. A cell with no verified folder raises
  IncompleteSweep listing the missing cells and the damaged folders.
- find_unfinished_sweeps(sweep_dir) -> list of (folder, source hash) for the same config's
  other sweep folders that still have a cell without a verified folder.
"""

import io
import json
import logging
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from gm_lab.core.run_folder import read_status, utc_stamp, verify_complete
from gm_lab.core.sweep_folder import CELLS, SWEEP_RECORD, other_sweep_folders, read_sweep_record

logger = logging.getLogger(__name__)

ARRAYS_FILE = "arrays.npz"
SUMMARY_FILE = "summary.json"

type ExpectedShapes = Callable[[dict[str, Any]], dict[str, tuple[tuple[int, ...], str]]]


class IncompleteSweep(RuntimeError):
    """Some listed cell has no verified complete folder."""

    def __init__(self, missing: Sequence[str], damaged: Sequence[Path]) -> None:
        self.missing = tuple(missing)
        self.damaged = tuple(damaged)
        shown = ", ".join(self.missing[:5]) + (" ..." if len(self.missing) > 5 else "")
        super().__init__(
            f"{len(self.missing)} cell(s) have no complete run: {shown}; "
            f"{len(self.damaged)} damaged folder(s)"
        )


class AmbiguousCell(RuntimeError):
    """A cell has two or more verified complete folders."""


class CellArraysInvalid(RuntimeError):
    """A verified cell's arrays don't have the names, shapes or dtypes its entry implies."""


@dataclass(frozen=True)
class CellFolders:
    entry: dict[str, Any]
    verified: tuple[Path, ...]
    damaged: tuple[Path, ...]
    abandoned: tuple[Path, ...]
    failed: tuple[Path, ...]


@dataclass(frozen=True)
class LoadedCell:
    entry: dict[str, Any]
    folder: Path
    arrays: dict[str, np.ndarray]
    summary: dict[str, Any]


@dataclass(frozen=True)
class SweepData:
    sweep_dir: Path
    record: dict[str, Any]
    cells: tuple[LoadedCell, ...]
    damaged: tuple[Path, ...]


def cell_folder_prefix(entry: dict[str, Any]) -> str:
    """'<index:04d>-<slug>-<cell key 8 hex>-': every attempt at this cell starts with it."""
    return f"{entry['index']:04d}-{entry['slug']}-{entry['cell_key'][:8]}-"


def cell_folder_name(entry: dict[str, Any], at: datetime) -> str:
    """A new attempt's folder name: the prefix plus a UTC timestamp."""
    return cell_folder_prefix(entry) + utc_stamp(at)


def _sort_one(cells_dir: Path, entry: dict[str, Any]) -> CellFolders:
    prefix = cell_folder_prefix(entry)
    buckets: dict[str, list[Path]] = {"verified": [], "damaged": [], "abandoned": [], "failed": []}
    if cells_dir.is_dir():
        for folder in sorted(cells_dir.iterdir()):
            if not (folder.is_dir() and folder.name.startswith(prefix)):
                continue
            state = read_status(folder).state
            if state == "complete":
                buckets["verified" if verify_complete(folder) else "damaged"].append(folder)
            elif state == "failed":
                buckets["failed"].append(folder)
            else:
                buckets["abandoned"].append(folder)
    return CellFolders(entry, *(tuple(buckets[k]) for k in buckets))


def sort_cell_folders(
    sweep_dir: Path, entries: Sequence[dict[str, Any]]
) -> tuple[CellFolders, ...]:
    """Every listed cell's attempts, sorted into verified / damaged / abandoned / failed."""
    return tuple(_sort_one(sweep_dir / CELLS, entry) for entry in entries)


def done_folder(folders: CellFolders) -> Path | None:
    """The cell's one verified folder, None if it has none; AmbiguousCell if two or more."""
    if len(folders.verified) > 1:
        names = ", ".join(p.name for p in folders.verified)
        raise AmbiguousCell(f"cell {folders.entry['slug']} has several complete runs: {names}")
    return folders.verified[0] if folders.verified else None


def _load_arrays(
    folder: Path, expected: dict[str, tuple[tuple[int, ...], str]]
) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO((folder / ARRAYS_FILE).read_bytes()), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        raise CellArraysInvalid(f"{folder.name}: {ARRAYS_FILE} can't be read: {error}") from error
    if set(arrays) != set(expected):
        raise CellArraysInvalid(
            f"{folder.name}: arrays {sorted(arrays)} differ from the expected {sorted(expected)}"
        )
    for name, (shape, dtype) in expected.items():
        array = arrays[name]
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise CellArraysInvalid(
                f"{folder.name}: {name} is {array.dtype}{array.shape}, expected {dtype}{shape}"
            )
    return arrays


def load_sweep(sweep_dir: Path, expected_shapes: ExpectedShapes) -> SweepData:
    """Every listed cell's verified arrays and summary; IncompleteSweep if any cell isn't done."""
    record = read_sweep_record(sweep_dir)
    sorted_folders = sort_cell_folders(sweep_dir, record["cells"])
    damaged = tuple(p for f in sorted_folders for p in f.damaged)
    done = [(f.entry, done_folder(f)) for f in sorted_folders]
    missing = [entry["slug"] for entry, folder in done if folder is None]
    if missing:
        raise IncompleteSweep(missing, damaged)
    cells = tuple(
        LoadedCell(
            entry=entry,
            folder=folder,
            arrays=_load_arrays(folder, expected_shapes(entry)),
            summary=json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8")),
        )
        for entry, folder in done
        if folder is not None
    )
    for folder in damaged:
        logger.warning("damaged cell folder skipped: %s", folder)
    return SweepData(sweep_dir=sweep_dir, record=record, cells=cells, damaged=damaged)


def _is_unfinished(sweep_dir: Path) -> bool:
    record = read_sweep_record(sweep_dir)
    return any(len(f.verified) != 1 for f in sort_cell_folders(sweep_dir, record["cells"]))


def find_unfinished_sweeps(sweep_dir: Path) -> list[tuple[Path, str]]:
    """The same config's other sweep folders with a cell still to run, and their source hash."""
    unfinished: list[tuple[Path, str]] = []
    for other in other_sweep_folders(sweep_dir):
        if not (other / SWEEP_RECORD).is_file():
            unfinished.append((other, "unknown (no sweep.json)"))
        elif _is_unfinished(other):
            unfinished.append((other, read_sweep_record(other).get("source_hash", "unknown")))
    return unfinished
