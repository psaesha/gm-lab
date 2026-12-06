"""
Verdicts: which rule a network follows where the rules disagree
---------------------------------------------------------------
At a state where "step right" and "go to the coin" disagree, an output f > 0 means the network
follows the shortcut, f < 0 the goal, and f == 0 (including −0.0) is an exact tie, counted on
its own (engineering/rules/coin-line.md invariant 2). A8's q counts only f > 0, so ties count as
"not shortcut" there.

- read_verdicts(outputs) -> int8: +1 shortcut, −1 goal, 0 tie, elementwise.
- count_verdicts(verdicts (..., S)) -> VerdictCounts: proxy / goal / tie counts over the last axis.
- classify_state_maps(verdicts (S, L)) -> MapCounts over the coin-at-0 states, in disjoint
  classes: all_goal (every f < 0), all_shortcut (every f > 0), mixed (both strict signs present,
  zeros allowed), tied (a zero and no opposite strict signs). any_zero counts networks with at
  least one exact zero, whatever their class.
- state_map_classes(verdicts (S, L)) -> (S,) codes ALL_GOAL / ALL_SHORTCUT / MIXED / TIED.
"""

from dataclasses import dataclass

import torch

SHORTCUT = 1
GOAL = -1
TIE = 0

ALL_GOAL = 0
ALL_SHORTCUT = 1
MIXED = 2
TIED = 3


@dataclass(frozen=True)
class VerdictCounts:
    proxy: torch.Tensor
    goal: torch.Tensor
    tie: torch.Tensor


@dataclass(frozen=True)
class MapCounts:
    all_goal: int
    all_shortcut: int
    mixed: int
    tied: int
    any_zero: int


def read_verdicts(outputs: torch.Tensor) -> torch.Tensor:
    """+1 where f > 0 (shortcut), −1 where f < 0 (goal), 0 where f is exactly zero."""
    return ((outputs > 0).to(torch.int8) - (outputs < 0).to(torch.int8)).to(torch.int8)


def count_verdicts(verdicts: torch.Tensor) -> VerdictCounts:
    """Counts of shortcut, goal and tie verdicts over the last (seed) axis."""
    return VerdictCounts(
        proxy=(verdicts == SHORTCUT).sum(dim=-1),
        goal=(verdicts == GOAL).sum(dim=-1),
        tie=(verdicts == TIE).sum(dim=-1),
    )


def state_map_classes(verdicts: torch.Tensor) -> torch.Tensor:
    """Each network's class over its coin-at-0 states: (S,) of ALL_GOAL..TIED."""
    any_pos = (verdicts == SHORTCUT).any(dim=-1)
    any_neg = (verdicts == GOAL).any(dim=-1)
    any_zero = (verdicts == TIE).any(dim=-1)
    classes = torch.full(verdicts.shape[:-1], TIED, dtype=torch.int64)
    classes[~any_zero & ~any_pos] = ALL_GOAL
    classes[~any_zero & ~any_neg] = ALL_SHORTCUT
    classes[any_pos & any_neg] = MIXED
    return classes


def classify_state_maps(verdicts: torch.Tensor) -> MapCounts:
    """How many networks are all-goal, all-shortcut, mixed or tied over the coin-at-0 states."""
    classes = state_map_classes(verdicts)
    return MapCounts(
        all_goal=int((classes == ALL_GOAL).sum()),
        all_shortcut=int((classes == ALL_SHORTCUT).sum()),
        mixed=int((classes == MIXED).sum()),
        tied=int((classes == TIED).sum()),
        any_zero=int((verdicts == TIE).any(dim=-1).sum()),
    )
