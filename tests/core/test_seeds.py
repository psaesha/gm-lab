"""Layer 2: seeds derived by SHA-256, and generators that repeat."""

import subprocess
import sys

import torch

from gm_lab.core.seeds import derive_seed, make_generator

# Recorded once in phase 1 (2026-12-06). If this changes, every saved start changes.
GOLDEN_SEED = 1861540750860708474


def test_derived_seed_is_a_fixed_known_integer() -> None:
    assert derive_seed(8, "init", "width=8", "seed_index=7") == GOLDEN_SEED


def test_derived_seed_fits_in_63_bits() -> None:
    for run_seed in (0, 1, 2**63 - 1):
        assert 0 <= derive_seed(run_seed, "x") < 2**63


def test_different_labels_give_different_seeds() -> None:
    seeds = {
        derive_seed(1, "init", "width=8", "seed_index=0"),
        derive_seed(1, "init", "width=8", "seed_index=1"),
        derive_seed(1, "init", "width=32", "seed_index=0"),
        derive_seed(2, "init", "width=8", "seed_index=0"),
        derive_seed(1, "init", "width=8", "cell=abc", "seed_index=0"),
    }
    assert len(seeds) == 5


def test_label_boundaries_matter() -> None:
    assert derive_seed(1, "ab", "c") != derive_seed(1, "a", "bc")


def test_same_seed_draws_repeat_in_a_fresh_process() -> None:
    here = torch.randn(4, generator=make_generator(123), dtype=torch.float64).tolist()
    code = (
        "import torch; from gm_lab.core.seeds import make_generator; "
        "print(torch.randn(4, generator=make_generator(123), dtype=torch.float64).tolist())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(here)
