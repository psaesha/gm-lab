"""
What a run records about itself
-------------------------------
The pieces that let anyone rebuild a run from its folder (experiments invariant 1).

- hash_source_tree(package_root): SHA-256 over every *.py file's relative path and bytes,
  in sorted order. Any code edit changes it; caches and non-Python files don't.
- read_git_state(repo_root): the commit and whether the tree had uncommitted changes. git is
  called with a 5 s timeout; if it fails (no git, no repo, no commits) the commit reads
  "no-commit" and the reason is kept. It never raises.
- collect_environment(device, threads): Python, torch and numpy versions, the platform
  string, the device, and the thread count read back from torch. No host or user name.
- library_versions(): the Python, torch and numpy versions (part of every sweep key).
- fraction_text(x): an exact number as text, "p/q" (or "p" for a whole number).
- canonical_json(obj): sorted-key, indented JSON bytes. Fractions become fraction_text, Decimals and
  paths become strings, tuples become lists, NaN and infinity are refused. The same object
  always gives the same bytes, so the output can be hashed.
"""

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

GIT_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool | None
    reason: str | None


def hash_source_tree(package_root: Path) -> str:
    """SHA-256 over the sorted relative paths and bytes of every .py file under package_root."""
    digest = hashlib.sha256()
    files = sorted(
        p
        for p in package_root.rglob("*.py")
        if "__pycache__" not in p.relative_to(package_root).parts
    )
    for path in files:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big") + relative)
        digest.update(len(content).to_bytes(8, "big") + content)
    return digest.hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=True,
    )
    return result.stdout.strip()


def read_git_state(repo_root: Path) -> GitState:
    """The current commit and dirtiness, or "no-commit" with the reason git couldn't say."""
    try:
        commit = _git(repo_root, "rev-parse", "--verify", "HEAD")
        dirty = _git(repo_root, "status", "--porcelain") != ""
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        return GitState(commit="no-commit", dirty=None, reason=str(detail).strip()[:300])
    return GitState(commit=commit, dirty=dirty, reason=None)


def collect_environment(device: str, threads: int) -> dict[str, object]:
    """Versions, platform, device and thread count; never the host or user name."""
    env: dict[str, object] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": device,
        "threads_requested": threads,
        "threads": torch.get_num_threads(),
    }
    if device == "cuda" and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def library_versions() -> dict[str, str]:
    """The Python, torch and numpy versions: part of every sweep key."""
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}


def fraction_text(value: Fraction) -> str:
    """An exact number as text: "1/200", or "3" for a whole number."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _to_json(value: object) -> object:
    if isinstance(value, Fraction):
        return fraction_text(value)
    if isinstance(value, Decimal | Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"cannot write {type(value).__name__} as JSON")


def canonical_json(obj: object) -> bytes:
    """Deterministic JSON bytes: sorted keys, exact fractions as "p/q", no NaN."""
    text = json.dumps(
        obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False, default=_to_json
    )
    return (text + "\n").encode("utf-8")
