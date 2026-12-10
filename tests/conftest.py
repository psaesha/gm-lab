"""Shared test fixtures: a ticking fake clock, a results folder in tmp_path, a seeded generator."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "coin_line"
FIXED_START = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)


def make_ticking_clock(start: datetime = FIXED_START) -> Callable[[], datetime]:
    """A clock that moves forward one millisecond per call, so every timestamp differs."""
    ticks: Iterator[int] = iter(range(10**9))

    def clock() -> datetime:
        return start + timedelta(milliseconds=next(ticks))

    return clock


@pytest.fixture
def fixed_clock() -> Callable[[], datetime]:
    return make_ticking_clock()


@pytest.fixture
def results_root(tmp_path: Path) -> Path:
    return tmp_path / "results"


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(20261206)


@pytest.fixture
def smoke_config_path() -> Path:
    return CONFIG_DIR / "smoke.toml"
