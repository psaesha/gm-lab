"""
Seeds and generators
--------------------
Every random draw in gm-lab comes from a torch.Generator built here, never from global
random state.

- derive_seed(run_seed, *labels): a 63-bit integer from SHA-256 of
  "gm_lab-seed-v1|<run_seed>|<label>|<label>…". The same inputs give the same seed on every
  machine and Python version (Python's hash() is salted per process, so it is never used).
  Labels name what the seed is for, e.g. ("init", "width=8", "seed_index=7").
- make_generator(seed): a CPU generator seeded with it.
"""

import hashlib

import torch

SEED_SCHEME = "gm_lab-seed-v1"
_SEED_MASK = 2**63 - 1


def derive_seed(run_seed: int, *labels: str) -> int:
    """A fixed 63-bit seed for this run seed and these labels."""
    text = f"{SEED_SCHEME}|{run_seed}|" + "|".join(labels)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _SEED_MASK


def make_generator(seed: int) -> torch.Generator:
    """A CPU torch generator seeded with seed."""
    return torch.Generator(device="cpu").manual_seed(seed)
