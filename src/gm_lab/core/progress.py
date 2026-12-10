"""Time left in a long run, from work units done so far (not cell counts: cells differ in cost).

estimate_time_left(done, total, elapsed) = elapsed × (total − done) / done; infinity before any
work is done.
"""

import math


def estimate_time_left(done_work: float, total_work: float, elapsed_seconds: float) -> float:
    """Seconds left if the rest goes at the rate so far; inf when nothing is done yet."""
    if done_work <= 0:
        return math.inf
    return max(0.0, elapsed_seconds * (total_work - done_work) / done_work)
