"""
Dead units
----------
A hidden unit is dead on a set of inputs when its preactivation u·x is ≤ 0 at every one of them:
with ReLU's slope 0 at 0 it then gets no gradient from that set and never moves.

- count_dead_units(preactivations (S, N, m)) -> (S): per seed, how many of the m units are
  dead on all N inputs.
- dead_unit_probability(inputs (N, 3)): the exact probability that a unit with u ~ N(0, I₃)
  (any σ: only u's direction matters) is dead on all the inputs. It is the solid angle of the
  inputs' polar cone over 4π, which equals ½ − (perimeter of the inputs' spherical convex
  hull)/(4π). Inputs must start with 1, so the hull can be found as the planar hull of the
  (p, c) points (the plane x₀ = 1 maps great circles to lines). If all points lie on one line
  the hull is an arc traversed twice; a single point has perimeter 0. The probability that
  all m units of a width-m network are dead is this number to the power m.
"""

import math

import torch

type Point = tuple[float, float]


def count_dead_units(preactivations: torch.Tensor) -> torch.Tensor:
    """Per seed, the number of units whose preactivation is ≤ 0 at every input."""
    return (preactivations <= 0).all(dim=1).sum(dim=1)


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _planar_hull(points: list[Point]) -> list[Point]:
    """Convex hull vertices in order (monotone chain), collinear points dropped."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    lower: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _angle(a: Point, b: Point) -> float:
    u = (1.0, a[0], a[1])
    v = (1.0, b[0], b[1])
    cross = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    return math.atan2(math.sqrt(sum(c * c for c in cross)), dot)


def dead_unit_probability(inputs: torch.Tensor) -> float:
    """Exact probability that one N(0, I₃) unit is dead on every input row (1, p, c)."""
    rows = inputs.tolist()
    if not rows or any(len(r) != 3 or r[0] != 1.0 for r in rows):
        raise ValueError("dead_unit_probability needs rows (1, p, c) starting with 1")
    hull = _planar_hull([(r[1], r[2]) for r in rows])
    if len(hull) == 1:
        perimeter = 0.0
    elif len(hull) == 2:
        perimeter = 2 * _angle(hull[0], hull[1])
    else:
        perimeter = sum(_angle(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull)))
    return 0.5 - perimeter / (4 * math.pi)
