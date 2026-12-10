"""
Runtime: dtype, threads, device and where the repo is
-----------------------------------------------------
- DTYPE: float64, used for every tensor gm-lab makes.
- pin_threads(n): fixes torch's CPU thread count (reruns are bit-identical only with threads
  pinned, MAIS/open-problems/O62/code/protocol.md:17-22) and returns the count read back.
- pick_device(name): "cpu", or "cuda" when a GPU is present; raises DeviceUnavailable otherwise.
- package_root(): the gm_lab package folder (its *.py files make up the source hash).
- repo_root(): the gm-lab folder (the nearest parent holding pyproject.toml).
"""

from pathlib import Path

import torch

DTYPE = torch.float64


class DeviceUnavailable(RuntimeError):
    """The config asks for a device this machine doesn't have."""


def pin_threads(n: int) -> int:
    """Use exactly n CPU threads in torch; return the count torch reports back."""
    torch.set_num_threads(n)
    return torch.get_num_threads()


def pick_device(name: str) -> torch.device:
    """The torch device for "cpu" or "cuda"; raises DeviceUnavailable for a missing GPU."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise DeviceUnavailable("the config asks for cuda, but no CUDA GPU is available")
        return torch.device("cuda")
    raise DeviceUnavailable(f"unknown device {name!r}")


def package_root() -> Path:
    """The gm_lab package folder, whose *.py files make up the source hash."""
    return Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    """The gm-lab repo folder: the nearest parent of this file holding pyproject.toml."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("no pyproject.toml above the gm_lab package")
