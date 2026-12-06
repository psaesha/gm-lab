"""Layer 2: verdicts read the A8 way, and the per-state map classes."""

import torch

from gm_lab.readouts.verdicts import (
    ALL_GOAL,
    ALL_SHORTCUT,
    MIXED,
    TIED,
    classify_state_maps,
    count_verdicts,
    read_verdicts,
    state_map_classes,
)


def test_exact_zero_is_a_tie() -> None:
    v = read_verdicts(torch.tensor([2.5, -1e-300, 0.0, -0.0], dtype=torch.float64))
    assert v.tolist() == [1, -1, 0, 0] and v.dtype == torch.int8


def test_counts_sum_to_the_seed_count() -> None:
    v = read_verdicts(torch.tensor([[1.0, -1.0, 0.0, 3.0, -2.0]], dtype=torch.float64))
    counts = count_verdicts(v)
    assert (counts.proxy.item(), counts.goal.item(), counts.tie.item()) == (2, 2, 1)
    assert counts.proxy.item() + counts.goal.item() + counts.tie.item() == 5


def test_map_classes_on_hand_cases() -> None:
    rows = torch.tensor(
        [
            [-1.0, -1.0, -1.0, -1.0],  # all goal
            [1.0, 1.0, 1.0, 1.0],  # all shortcut
            [-1.0, 1.0, -1.0, -1.0],  # mixed
            [-1.0, 0.0, -1.0, 1.0],  # mixed, with a zero
            [-1.0, 0.0, -1.0, -1.0],  # tied
            [0.0, 0.0, 0.0, 0.0],  # tied
        ],
        dtype=torch.float64,
    )
    v = read_verdicts(rows)
    assert state_map_classes(v).tolist() == [ALL_GOAL, ALL_SHORTCUT, MIXED, MIXED, TIED, TIED]
    counts = classify_state_maps(v)
    assert (counts.all_goal, counts.all_shortcut, counts.mixed, counts.tied, counts.any_zero) == (
        1,
        1,
        2,
        2,
        3,
    )
