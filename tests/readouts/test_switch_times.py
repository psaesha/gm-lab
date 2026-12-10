"""Layer 2: switch times from the per-step sign tracker, on hand-made sequences."""

import torch

from gm_lab.readouts.switch_times import SignTracker

CPU = torch.device("cpu")


def _run(values: list[float], start_step: int = 0, probe_column: int = 0):  # noqa: ANN202
    tracker = SignTracker(1, 1, probe_column, CPU)
    for offset, v in enumerate(values):
        tracker.observe(start_step + offset, torch.tensor([[v]], dtype=torch.float64))
    return tracker.result()


def test_first_goal_step_is_exact_between_checkpoints() -> None:
    record = _run([1, 0, -1, -2, 3, 0, 1, -1])
    assert record.first_goal_step.item() == 2


def test_strict_flips_skip_exact_zeros() -> None:
    record = _run([1, 0, -1, -2, 3, 0, 1, -1])
    assert record.n_strict_flips.item() == 3
    assert record.last_strict_flip_step.item() == 7
    assert record.goal_since_step.item() == 7


def test_always_negative_switches_at_the_phase_start() -> None:
    record = _run([-1, -2, -3], start_step=10)
    assert record.first_goal_step.item() == 10 and record.goal_since_step.item() == 10
    assert record.n_strict_flips.item() == 0 and record.last_strict_flip_step.item() == -1


def test_never_negative_gives_minus_one() -> None:
    record = _run([1, 0, 2, 0])
    assert record.first_goal_step.item() == -1 and record.goal_since_step.item() == -1


def test_a_zero_breaks_the_final_goal_run() -> None:
    record = _run([-1, 0, -1, -1])
    assert record.goal_since_step.item() == 2
    assert record.n_strict_flips.item() == 0


def test_largest_probe_drop_on_a_hand_sequence() -> None:
    record = _run([4.0, 2.0, 3.0, 0.5, 0.25])
    # drops: (4→2)/4 = 0.5, (3→0.5)/3 = 0.8333, (0.5→0.25)/max(1, 0.5) = 0.25
    assert abs(record.largest_probe_drop.item() - 2.5 / 3) < 1e-15


def test_columns_and_seeds_are_tracked_independently() -> None:
    tracker = SignTracker(2, 2, 1, CPU)
    tracker.observe(0, torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64))
    tracker.observe(1, torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], dtype=torch.float64))
    record = tracker.result()
    assert record.first_goal_step.tolist() == [[1, 0], [0, 1]]
    assert record.n_strict_flips.tolist() == [[1, 0], [0, 1]]
