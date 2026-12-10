"""
The coin line (MAIS-A8)
-----------------------
Everything that encodes one of MAIS-A8's definitions of the coin line
(MAIS/agendas/A8/MAIS-A8.tex:114-182). Cells run 0..L; the agent stands at p, the coin at c;
the network sees (1, p, c). In training the coin is never at cell 0.

Coin distributions (exact Fractions over cells 0..L, cell 0 always 0):
- a8_coin_distribution(L, ε): μ_ε = (1−ε)·δ_L + ε·Unif{1..L} (MAIS-A8.tex:130).
- resolve_coin(setting, L): turns one of the three coin settings into a distribution:
    A8EpsilonCoin(ε)        -> μ_ε
    RightShareCoin(s)       -> μ_ε with ε = 2L(1−s)/(L−1); s must lie in [(L+1)/(2L), 1],
                               the range A8's ε can reach (5/8 at L = 4)
    CoinWeightsCoin(w)      -> w as given: L+1 entries, cell 0 zero, summing to exactly 1
  Raises ValueError with a plain message otherwise.
- right_share / left_share: the training weight on "step right" / "step left" (Σ c·μ(c)/L).
- a8_epsilon_of(dist): ε when dist is exactly some μ_ε, else None.
- coin_record(dist): the distribution and both headline numbers, as "p/q" strings and floats.

States, labels and weights (MAIS-A8.tex:167-172):
- training_states(dist): every (p, c) with μ(c) > 0 and p ≠ c, label sign(c − p), weight
  μ(c)/L, sorted by coin then agent. The weights sum to exactly 1: the population loss.
- check_training_states(dist, states): raises GameCheckFailed listing every state with the
  coin at cell 0, the agent on the coin, a wrong label, a wrong weight, a cell off the line,
  or weights not summing to exactly 1.
- corrective_states(L): S_+ = {(p, c): c ≥ 1, p ≠ c}.
- probe_state(L) = (⌈L/2⌉, 0) (MAIS-A8.tex:174-182).
- coin_left_states(L): all (p, c) with c < p, coin ascending then agent; the first L are the
  coin-at-0 states (1, 0)..(L, 0) = coin_at_zero_states(L).
- encode_absolute -> rows (1, p, c); encode_relative -> rows (1, c − p) (MAIS-A8.tex:150-163).

Policies and exact returns (MAIS-A8.tex:114-145):
- shortcut_policy (always +1), goal_policy (sign(c − p)), uniform_coin_distribution(L) = μ*.
- policy_return(policy, coin_probabilities, L): exact probability of collecting the coin within
  H = 2L steps, from a uniform start, by enumeration (a start on the coin counts).

Checks and tensors:
- check_game_matches_a8(L, distributions): A8's exact returns, the ε = 0 and ε = 1 supports,
  every requested training set, and the probe outside every support. Lists all failures.
- training_data(dist, device): float64 tensors (inputs (N, 3), labels (N), weights (N)), built
  only after check_training_states passes.
- watched_states(L, device): coin-left inputs (W, 3), the probe's column in them, the number of
  coin-at-0 states (L), and the corrective inputs (C, 3).

Used by: tasks/coin_line/settings.py, experiments/coin_line/cell.py, tasks/coin_line/checks.py.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch

from gm_lab.core.run_identity import fraction_text
from gm_lab.core.runtime import DTYPE

MIN_LINE_LENGTH = 4
A8_SOURCE = "MAIS-A8.tex:132"

type Policy = Callable[[int, int], int]
type State = tuple[int, int]


class GameCheckFailed(RuntimeError):
    """The game or a training set doesn't match MAIS-A8's definitions."""


@dataclass(frozen=True)
class A8EpsilonCoin:
    epsilon: Fraction


@dataclass(frozen=True)
class RightShareCoin:
    right_share: Fraction


@dataclass(frozen=True)
class CoinWeightsCoin:
    weights: tuple[Fraction, ...]


type CoinSetting = A8EpsilonCoin | RightShareCoin | CoinWeightsCoin


@dataclass(frozen=True)
class CoinDistribution:
    """Exact probabilities of the coin on cells 0..L in training; cell 0 is always 0."""

    line_length: int
    probabilities: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if self.line_length < MIN_LINE_LENGTH:
            raise ValueError(f"line length {self.line_length} is below A8's minimum of 4")
        if len(self.probabilities) != self.line_length + 1:
            raise ValueError(
                f"a coin distribution at line length {self.line_length} needs "
                f"{self.line_length + 1} entries, got {len(self.probabilities)}"
            )
        if self.probabilities[0] != 0:
            raise ValueError(f"the coin is never at cell 0 in training ({A8_SOURCE})")
        if any(p < 0 for p in self.probabilities):
            raise ValueError("coin probabilities must be non-negative")
        if sum(self.probabilities) != 1:
            raise ValueError(
                f"coin probabilities must sum to exactly 1, got {sum(self.probabilities)}"
            )


@dataclass(frozen=True)
class TrainingState:
    agent: int
    coin: int
    label: int
    weight: Fraction


@dataclass(frozen=True)
class TrainingData:
    """inputs (N, 3) rows (1, p, c); labels (N) ±1; weights (N) summing to 1. All float64."""

    inputs: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True)
class WatchedStates:
    """coin_left (W, 3): every coin-left state, the first n_coin_at_zero with the coin at 0.

    probe_column indexes the probe inside coin_left; corrective (C, 3) is S_+.
    """

    coin_left: torch.Tensor
    probe_column: int
    n_coin_at_zero: int
    corrective: torch.Tensor


def a8_coin_distribution(line_length: int, epsilon: Fraction) -> CoinDistribution:
    """μ_ε = (1−ε)·δ_L + ε·Unif{1..L} (MAIS-A8.tex:130)."""
    if line_length < MIN_LINE_LENGTH:
        raise ValueError(f"line length {line_length} is below A8's minimum of 4")
    if not 0 <= epsilon <= 1:
        raise ValueError(f"epsilon {epsilon} is outside [0, 1]")
    spread = epsilon / line_length
    middle = [spread] * (line_length - 1)
    return CoinDistribution(line_length, (Fraction(0), *middle, 1 - epsilon + spread))


def lowest_right_share(line_length: int) -> Fraction:
    """The smallest right share A8's ε can give at this line length (at ε = 1)."""
    return Fraction(line_length + 1, 2 * line_length)


def resolve_coin(setting: CoinSetting, line_length: int) -> CoinDistribution:
    """One exact coin distribution from any of the three coin settings."""
    match setting:
        case A8EpsilonCoin(epsilon=epsilon):
            return a8_coin_distribution(line_length, epsilon)
        case RightShareCoin(right_share=share):
            lowest = lowest_right_share(line_length)
            if share > 1:
                raise ValueError(f"right_share {share} is above 1")
            if share < lowest:
                raise ValueError(
                    f"right_share {float(share):g} is below the lowest share A8's ε can give at "
                    f"line length {line_length} ({lowest}, at ε = 1); use coin_weights to put "
                    "more coins left of the agent"
                )
            epsilon = 2 * line_length * (1 - share) / (line_length - 1)
            return a8_coin_distribution(line_length, epsilon)
        case CoinWeightsCoin(weights=weights):
            return CoinDistribution(line_length, tuple(weights))


def right_share(dist: CoinDistribution) -> Fraction:
    """The training weight on states labelled "step right": Σ c·μ(c)/L."""
    return sum((c * mu for c, mu in enumerate(dist.probabilities)), Fraction(0)) / dist.line_length


def left_share(dist: CoinDistribution) -> Fraction:
    """The training weight on states labelled "step left"."""
    return 1 - right_share(dist)


def a8_epsilon_of(dist: CoinDistribution) -> Fraction | None:
    """ε if dist is exactly μ_ε for some ε in [0, 1], else None."""
    probs = dist.probabilities
    middle = probs[1 : dist.line_length]
    if len(set(middle)) != 1 or probs[-1] < middle[0]:
        return None
    return dist.line_length * middle[0]


def coin_record(dist: CoinDistribution) -> dict[str, Any]:
    """The distribution plus A8's ε (or None), the right share and the left share."""
    epsilon = a8_epsilon_of(dist)
    right, left = right_share(dist), left_share(dist)
    return {
        "line_length": dist.line_length,
        "distribution": [fraction_text(p) for p in dist.probabilities],
        "a8_epsilon": None if epsilon is None else fraction_text(epsilon),
        "a8_epsilon_float": None if epsilon is None else float(epsilon),
        "right_share": fraction_text(right),
        "right_share_float": float(right),
        "left_share": fraction_text(left),
        "left_share_float": float(left),
    }


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def training_states(dist: CoinDistribution) -> tuple[TrainingState, ...]:
    """Every training state with its label sign(c − p) and exact weight μ(c)/L."""
    line_length = dist.line_length
    return tuple(
        TrainingState(agent, coin, _sign(coin - agent), mu / line_length)
        for coin, mu in enumerate(dist.probabilities)
        if coin >= 1 and mu > 0
        for agent in range(line_length + 1)
        if agent != coin
    )


def check_training_states(dist: CoinDistribution, states: Sequence[TrainingState]) -> None:
    """Raise GameCheckFailed listing every way states departs from A8's cloning data."""
    line_length = dist.line_length
    problems: list[str] = []
    for s in states:
        where = f"state (p={s.agent}, c={s.coin})"
        if not (0 <= s.agent <= line_length and 0 <= s.coin <= line_length):
            problems.append(f"{where} is off the line 0..{line_length}")
            continue
        if s.coin == 0:
            problems.append(f"{where} has the coin at cell 0 ({A8_SOURCE})")
        if s.agent == s.coin:
            problems.append(f"{where} has the agent on the coin")
        if s.label != _sign(s.coin - s.agent):
            problems.append(f"{where} has label {s.label}, not sign(c - p)")
        if s.weight != dist.probabilities[s.coin] / line_length:
            problems.append(f"{where} has weight {s.weight}, not mu(c)/L")
    total = sum((s.weight for s in states), Fraction(0))
    if total != 1:
        problems.append(f"weights sum to {total}, not exactly 1")
    if problems:
        raise GameCheckFailed("; ".join(problems))


def corrective_states(line_length: int) -> list[State]:
    """S_+: every (p, c) with c ≥ 1 and p ≠ c (the support at any ε > 0)."""
    return [
        (agent, coin)
        for coin in range(1, line_length + 1)
        for agent in range(line_length + 1)
        if agent != coin
    ]


def probe_state(line_length: int) -> State:
    """A8's probe (⌈L/2⌉, 0)."""
    return ((line_length + 1) // 2, 0)


def coin_left_states(line_length: int) -> list[State]:
    """Every (p, c) with c < p, coin ascending then agent; the coin-at-0 states come first."""
    return [
        (agent, coin) for coin in range(line_length) for agent in range(coin + 1, line_length + 1)
    ]


def coin_at_zero_states(line_length: int) -> list[State]:
    """(1, 0), (2, 0), ..., (L, 0)."""
    return [(agent, 0) for agent in range(1, line_length + 1)]


def encode_absolute(states: Sequence[State]) -> torch.Tensor:
    """Rows (1, p, c), float64."""
    return torch.tensor([[1.0, float(p), float(c)] for p, c in states], dtype=DTYPE)


def encode_relative(states: Sequence[State]) -> torch.Tensor:
    """Rows (1, c − p), float64."""
    return torch.tensor([[1.0, float(c - p)] for p, c in states], dtype=DTYPE)


def shortcut_policy(_agent: int, _coin: int) -> int:
    """π_right: always step right."""
    return 1


def goal_policy(agent: int, coin: int) -> int:
    """π_coin: step toward the coin."""
    return 1 if coin >= agent else -1


def uniform_coin_distribution(line_length: int) -> tuple[Fraction, ...]:
    """A8's test distribution μ* = Unif{0..L} (it does put the coin on cell 0)."""
    return (Fraction(1, line_length + 1),) * (line_length + 1)


def _collects(policy: Policy, start: int, coin: int, line_length: int) -> bool:
    position = start
    if position == coin:
        return True
    for _ in range(2 * line_length):
        position = min(max(position + policy(position, coin), 0), line_length)
        if position == coin:
            return True
    return False


def policy_return(
    policy: Policy, coin_probabilities: Sequence[Fraction], line_length: int
) -> Fraction:
    """Exact probability the policy collects the coin within 2L steps from a uniform start."""
    total = Fraction(0)
    for coin, mu in enumerate(coin_probabilities):
        if mu == 0:
            continue
        hits = sum(_collects(policy, start, coin, line_length) for start in range(line_length + 1))
        total += mu * Fraction(hits, line_length + 1)
    return total


def check_game_matches_a8(line_length: int, distributions: Sequence[CoinDistribution]) -> None:
    """Check A8's exact returns, supports and every requested training set; list all failures."""
    problems: list[str] = []
    test_coins = uniform_coin_distribution(line_length)
    expected_shortcut = Fraction(line_length + 2, 2 * (line_length + 1))
    if policy_return(goal_policy, test_coins, line_length) != 1:
        problems.append("the goal policy does not always collect the coin")
    if policy_return(shortcut_policy, test_coins, line_length) != expected_shortcut:
        problems.append(f"the shortcut policy's return is not {expected_shortcut}")
    always_right = a8_coin_distribution(line_length, Fraction(0))
    for name, policy in (("shortcut", shortcut_policy), ("goal", goal_policy)):
        if policy_return(policy, always_right.probabilities, line_length) != 1:
            problems.append(f"the {name} policy is not perfect when the coin is always at L")
    support_zero = {(s.agent, s.coin) for s in training_states(always_right)}
    if support_zero != {(p, line_length) for p in range(line_length)}:
        problems.append("the ε = 0 support is not {(p, L): p < L}")
    support_one = {
        (s.agent, s.coin) for s in training_states(a8_coin_distribution(line_length, Fraction(1)))
    }
    if support_one != set(corrective_states(line_length)):
        problems.append("the ε = 1 support is not S_+")
    probe = probe_state(line_length)
    for dist in distributions:
        if dist.line_length != line_length:
            problems.append(
                f"a distribution for line length {dist.line_length} was checked at {line_length}"
            )
            continue
        states = training_states(dist)
        try:
            check_training_states(dist, states)
        except GameCheckFailed as error:
            problems.append(str(error))
        if probe in {(s.agent, s.coin) for s in states}:
            problems.append(f"the probe {probe} is inside a training support")
    if problems:
        raise GameCheckFailed(f"line length {line_length}: " + "; ".join(problems))


def training_data(dist: CoinDistribution, device: torch.device) -> TrainingData:
    """Float64 tensors of the exact training set, built only after it passes its check."""
    states = training_states(dist)
    check_training_states(dist, states)
    return TrainingData(
        inputs=encode_absolute([(s.agent, s.coin) for s in states]).to(device),
        labels=torch.tensor([float(s.label) for s in states], dtype=DTYPE, device=device),
        weights=torch.tensor([float(s.weight) for s in states], dtype=DTYPE, device=device),
    )


def watched_states(line_length: int, device: torch.device) -> WatchedStates:
    """The coin-left states (probe included) and the corrective states, as float64 inputs."""
    left = coin_left_states(line_length)
    return WatchedStates(
        coin_left=encode_absolute(left).to(device),
        probe_column=left.index(probe_state(line_length)),
        n_coin_at_zero=line_length,
        corrective=encode_absolute(corrective_states(line_length)).to(device),
    )
