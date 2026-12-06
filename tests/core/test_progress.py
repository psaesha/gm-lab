"""Layer 2: time left, from work done so far."""

import math

from gm_lab.core.progress import estimate_time_left


def test_time_left_scales_with_work_not_cells() -> None:
    assert estimate_time_left(done_work=25, total_work=100, elapsed_seconds=10.0) == 30.0


def test_nothing_done_yet_is_unknown() -> None:
    assert math.isinf(estimate_time_left(done_work=0, total_work=100, elapsed_seconds=5.0))


def test_all_done_is_zero() -> None:
    assert estimate_time_left(done_work=100, total_work=100, elapsed_seconds=5.0) == 0.0
