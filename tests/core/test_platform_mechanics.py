"""Layer 1/2: characterisation tests of the platform behaviour this code relies on.

Each test pins one fact about torch, numpy, the OS or pytest that the plan's "Verified facts"
could not check in advance. A failure here means the platform changed under us: stop and
report it, never loosen the test.
"""

import fcntl
import math
import os
import subprocess
import sys
import tomllib
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import torch

# Recorded once in phase 1 (2026-12-06, torch 2.15.0+cpu): the first four float64 normal draws
# from a CPU generator seeded with 20261206.
GOLDEN_FIRST_DRAWS = [
    0.02741608514864816,
    1.1492419928857238,
    -0.2826039187185629,
    -1.1917633773455831,
]


def test_torch_relu_backward_at_zero() -> None:
    """torch's ReLU slope at exactly 0 is 0, as A8 requires (MAIS-A8.tex:54).

    If this fails, the package's closed-form gradients are unaffected (they mask with pre > 0),
    but any later autograd code (the RL phase) must not rely on torch.relu at zero.
    """
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    torch.relu(x).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.0, 0.0, 0.0]


def test_same_seed_generator_draws_repeat() -> None:
    """A CPU generator with a fixed seed gives the same float64 normals on every run and version."""
    gen = torch.Generator().manual_seed(20261206)
    assert torch.randn(4, generator=gen, dtype=torch.float64).tolist() == GOLDEN_FIRST_DRAWS


def test_logaddexp_and_sigmoid_at_extreme_margins() -> None:
    """The stable loss and its slope stay exact where the naive forms cancel to zero."""
    m = torch.tensor([-37.0, 37.0, -800.0, 800.0], dtype=torch.float64)
    loss = torch.logaddexp(torch.zeros_like(m), -m)
    assert loss[0].item() == 37.0
    assert loss[1].item() == pytest.approx(8.533047625744066e-17, rel=1e-12)
    assert loss[2].item() == 800.0 and loss[3].item() == 0.0
    slope = torch.sigmoid(-m)
    assert slope[1].item() == pytest.approx(8.533047625744066e-17, rel=1e-12)
    assert 1.0 - torch.sigmoid(m[1]).item() == 0.0  # why the code never writes 1 - sigmoid
    assert slope[3].item() == 0.0


def test_os_link_refuses_an_existing_name(tmp_path: Path) -> None:
    """Write-once relies on a hard link failing when the target name exists."""
    (tmp_path / "a").write_bytes(b"1")
    (tmp_path / "b").write_bytes(b"2")
    with pytest.raises(FileExistsError):
        os.link(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == b"2"


def test_numpy_load_without_pickle_refuses_object_arrays(tmp_path: Path) -> None:
    """A planted object array in a run folder can't run code when loaded."""
    path = tmp_path / "x.npz"
    np.savez(path, bad=np.array([{"a": 1}], dtype=object))
    with np.load(path, allow_pickle=False) as data, pytest.raises(ValueError):
        _ = data["bad"]


def test_tomllib_reads_decimals_exactly_in_mixed_arrays() -> None:
    """Config numbers keep their exact decimal value, and mixed arrays parse."""
    table = tomllib.loads('w = [0, "1/2", 0.005]\nx = inf\n', parse_float=Decimal)
    assert table["w"] == [0, "1/2", Decimal("0.005")]
    assert not table["x"].is_finite()


def test_flock_is_released_when_the_holder_dies(tmp_path: Path) -> None:
    """The sweep lock frees itself when a killed run's process goes away."""
    target = tmp_path / ".lock"
    target.touch()
    code = (
        "import fcntl, sys, time\nf = open(sys.argv[1], 'a')\n"
        "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\nprint('held', flush=True)\ntime.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(target)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with open(target, "a") as f, pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        holder.kill()
        holder.wait()
    with open(target, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_pytest_dash_m_slow_overrides_the_default_skip(tmp_path: Path) -> None:
    """`pytest -m slow <path>` runs slow tests even though addopts deselects them by default."""
    test_file = tmp_path / "test_dummy_slow.py"
    test_file.write_text("import pytest\n\n@pytest.mark.slow\ndef test_dummy():\n    assert True\n")
    repo = Path(__file__).resolve().parents[2]
    base = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--rootdir", str(repo)]
    config = ["-c", str(repo / "pyproject.toml")]
    default = subprocess.run([*base, *config, str(test_file)], capture_output=True, text=True)
    assert "1 deselected" in default.stdout
    slow = subprocess.run(
        [*base, *config, "-m", "slow", str(test_file)], capture_output=True, text=True
    )
    assert "1 passed" in slow.stdout, slow.stdout


def test_float64_is_ieee_double() -> None:
    assert torch.finfo(torch.float64).eps == math.ulp(1.0)
