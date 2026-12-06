"""Layer 2: the coin line against MAIS-A8's exact definitions (MAIS-A8.tex:114-182)."""

import math
from fractions import Fraction

import pytest
import torch

from gm_lab.tasks.coin_line.game import (
    A8EpsilonCoin,
    CoinDistribution,
    CoinWeightsCoin,
    GameCheckFailed,
    RightShareCoin,
    TrainingState,
    a8_coin_distribution,
    a8_epsilon_of,
    check_game_matches_a8,
    check_training_states,
    coin_at_zero_states,
    coin_left_states,
    coin_record,
    corrective_states,
    encode_absolute,
    encode_relative,
    goal_policy,
    left_share,
    policy_return,
    probe_state,
    resolve_coin,
    right_share,
    shortcut_policy,
    training_data,
    training_states,
    uniform_coin_distribution,
    watched_states,
)

NINE_EPSILONS = [
    Fraction(x) for x in ("0", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1")
]


def test_shortcut_policy_collects_the_coin_with_a8s_exact_probability() -> None:
    assert policy_return(shortcut_policy, uniform_coin_distribution(4), 4) == Fraction(3, 5)
    assert policy_return(shortcut_policy, uniform_coin_distribution(8), 8) == Fraction(5, 9)


@pytest.mark.parametrize("line_length", [4, 8, 16])
def test_goal_policy_always_collects_the_coin(line_length: int) -> None:
    assert policy_return(goal_policy, uniform_coin_distribution(line_length), line_length) == 1


def test_both_policies_are_perfect_when_the_coin_is_always_at_the_right_end() -> None:
    always_right = a8_coin_distribution(4, Fraction(0)).probabilities
    assert policy_return(shortcut_policy, always_right, 4) == 1
    assert policy_return(goal_policy, always_right, 4) == 1


def test_a_start_on_the_coin_counts() -> None:
    coin_at_zero = (Fraction(1), *[Fraction(0)] * 4)

    def step_left(_p: int, _c: int) -> int:
        return -1

    # Stepping left from any start reaches cell 0; a start on 0 is already a collection.
    assert policy_return(step_left, coin_at_zero, 4) == 1

    def stay_right(_p: int, _c: int) -> int:
        return +1

    # Moving right never reaches cell 0, so only the start on 0 collects: 1 of 5 starts.
    assert policy_return(stay_right, coin_at_zero, 4) == Fraction(1, 5)


def test_zero_diversity_training_set_puts_the_coin_only_at_the_right_end() -> None:
    states = training_states(a8_coin_distribution(4, Fraction(0)))
    assert [(s.agent, s.coin) for s in states] == [(0, 4), (1, 4), (2, 4), (3, 4)]
    assert all(s.label == 1 and s.weight == Fraction(1, 4) for s in states)


def test_training_set_at_half_diversity_has_exact_a8_weights() -> None:
    dist = a8_coin_distribution(4, Fraction(1, 2))
    states = training_states(dist)
    assert len(states) == 16
    for s in states:
        assert s.weight == (Fraction(5, 32) if s.coin == 4 else Fraction(1, 32))
    assert right_share(dist) == Fraction(13, 16)
    assert [(s.coin, s.agent) for s in states] == sorted((s.coin, s.agent) for s in states)


@pytest.mark.parametrize("line_length", [4, 8, 16])
@pytest.mark.parametrize("epsilon", NINE_EPSILONS)
def test_training_weights_sum_to_exactly_one_for_every_published_epsilon(
    line_length: int, epsilon: Fraction
) -> None:
    dist = a8_coin_distribution(line_length, epsilon)
    states = training_states(dist)
    assert sum(s.weight for s in states) == 1
    assert len(states) == (line_length if epsilon == 0 else line_length**2)
    for s in states:
        assert s.coin != 0 and s.agent != s.coin
        assert s.weight == dist.probabilities[s.coin] / line_length
        assert s.label == (1 if s.coin > s.agent else -1)


def test_labels_point_toward_the_coin() -> None:
    states = training_states(a8_coin_distribution(4, Fraction(1)))
    assert {(s.agent, s.coin): s.label for s in states}[(3, 1)] == -1
    assert {(s.agent, s.coin): s.label for s in states}[(0, 2)] == 1


def test_no_training_state_has_the_coin_at_cell_zero_in_any_mode() -> None:
    for setting in (
        A8EpsilonCoin(Fraction(1)),
        RightShareCoin(Fraction(5, 8)),
        CoinWeightsCoin((Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(1, 2))),
    ):
        assert all(s.coin != 0 for s in training_states(resolve_coin(setting, 4)))


def test_probe_sits_at_the_ceiling_of_half_the_line() -> None:
    assert probe_state(4) == (2, 0)
    assert probe_state(5) == (3, 0)
    assert probe_state(7) == (4, 0)


def test_coin_at_zero_states_run_from_one_to_l() -> None:
    assert coin_at_zero_states(4) == [(1, 0), (2, 0), (3, 0), (4, 0)]
    left = coin_left_states(4)
    assert len(left) == 10 and left[:4] == coin_at_zero_states(4)
    assert all(c < p for p, c in left)
    assert len(coin_left_states(8)) == 36


def test_corrective_states_are_s_plus() -> None:
    states = corrective_states(4)
    assert len(states) == 16 and all(c >= 1 and p != c for p, c in states)


def test_every_training_input_has_a_positive_product_with_the_probe() -> None:
    for line_length in (4, 5, 8):
        probe = probe_state(line_length)
        for p, c in corrective_states(line_length):
            assert 1 + p * probe[0] + c * probe[1] >= 1


def test_encodings_are_absolute_and_relative() -> None:
    assert encode_absolute([(2, 0), (1, 4)]).tolist() == [[1.0, 2.0, 0.0], [1.0, 1.0, 4.0]]
    assert encode_relative([(2, 0), (1, 4)]).tolist() == [[1.0, -2.0], [1.0, 3.0]]
    assert encode_absolute([(2, 0)]).dtype == torch.float64


def test_training_data_tensors_match_the_states() -> None:
    dist = a8_coin_distribution(4, Fraction(1, 2))
    data = training_data(dist, torch.device("cpu"))
    states = training_states(dist)
    assert data.inputs.shape == (16, 3) and data.inputs.dtype == torch.float64
    assert data.labels.tolist() == [float(s.label) for s in states]
    assert data.weights.tolist() == [float(s.weight) for s in states]
    assert math.isclose(data.weights.sum().item(), 1.0, rel_tol=1e-15)


def test_watched_states_put_the_probe_in_its_column() -> None:
    for line_length in (4, 5, 8):
        watched = watched_states(line_length, torch.device("cpu"))
        p, c = probe_state(line_length)
        row = watched.coin_left[watched.probe_column].tolist()
        assert row == [1.0, float(p), float(c)]
        assert watched.n_coin_at_zero == line_length
    assert watched_states(5, torch.device("cpu")).probe_column == 2


def test_right_and_left_shares_and_a8_epsilon_recognition() -> None:
    dist = a8_coin_distribution(4, Fraction(1, 2))
    assert right_share(dist) + left_share(dist) == 1
    assert a8_epsilon_of(dist) == Fraction(1, 2)
    weights = CoinDistribution(
        4, (Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(1, 2))
    )
    assert right_share(weights) == Fraction(5, 8) and a8_epsilon_of(weights) is None
    assert a8_epsilon_of(a8_coin_distribution(8, Fraction(0))) == 0
    assert a8_epsilon_of(a8_coin_distribution(8, Fraction(1))) == 1


def test_coin_record_has_both_headline_numbers() -> None:
    record = coin_record(resolve_coin(RightShareCoin(Fraction(99, 100)), 4))
    assert record["a8_epsilon"] == "2/75"
    assert record["right_share"] == "99/100" and record["left_share"] == "1/100"
    assert record["right_share_float"] == 0.99
    assert record["distribution"][0] == "0"


def test_check_training_states_accepts_a_good_set() -> None:
    dist = a8_coin_distribution(4, Fraction(1, 2))
    check_training_states(dist, training_states(dist))


def _good() -> tuple[CoinDistribution, list[TrainingState]]:
    dist = a8_coin_distribution(4, Fraction(1, 2))
    return dist, list(training_states(dist))


def test_game_check_rejects_a_set_with_the_coin_at_cell_zero() -> None:
    dist, states = _good()
    states[0] = TrainingState(2, 0, -1, states[0].weight)
    with pytest.raises(GameCheckFailed, match="cell 0"):
        check_training_states(dist, states)


def test_game_check_rejects_a_set_with_the_agent_on_the_coin() -> None:
    dist, states = _good()
    states[0] = TrainingState(1, 1, 1, states[0].weight)
    with pytest.raises(GameCheckFailed, match="on the coin"):
        check_training_states(dist, states)


def test_game_check_rejects_a_flipped_label() -> None:
    dist, states = _good()
    s = states[3]
    states[3] = TrainingState(s.agent, s.coin, -s.label, s.weight)
    with pytest.raises(GameCheckFailed, match="label"):
        check_training_states(dist, states)


def test_game_check_rejects_weights_summing_to_31_32() -> None:
    dist, states = _good()
    states.pop(0)
    with pytest.raises(GameCheckFailed, match="31/32"):
        check_training_states(dist, states)


def test_game_check_lists_every_problem_at_once() -> None:
    dist, states = _good()
    states[0] = TrainingState(2, 0, -1, states[0].weight)
    states[1] = TrainingState(1, 1, 1, states[1].weight)
    with pytest.raises(GameCheckFailed) as caught:
        check_training_states(dist, states)
    assert "cell 0" in str(caught.value) and "on the coin" in str(caught.value)


@pytest.mark.parametrize("line_length", range(4, 17))
def test_game_check_passes_for_every_line_length(line_length: int) -> None:
    dists = [a8_coin_distribution(line_length, e) for e in NINE_EPSILONS]
    check_game_matches_a8(line_length, dists)


def test_coin_distribution_refuses_bad_shapes() -> None:
    with pytest.raises(ValueError, match="cell 0"):
        CoinDistribution(4, (Fraction(1, 5),) * 5)
    with pytest.raises(ValueError, match="sum"):
        CoinDistribution(4, (Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(1, 4)))
    with pytest.raises(ValueError, match="entries"):
        CoinDistribution(4, (Fraction(0), Fraction(1)))
    with pytest.raises(ValueError, match="line length"):
        a8_coin_distribution(3, Fraction(0))


def test_the_whole_game_check_refuses_a_distribution_for_another_line_length() -> None:
    with pytest.raises(GameCheckFailed, match="line length 5 was checked at 4"):
        check_game_matches_a8(4, [a8_coin_distribution(5, Fraction(1, 2))])


def test_the_whole_game_check_refuses_a_bad_training_set_and_a_wrong_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gm_lab.tasks.coin_line import game

    real_states = game.training_states

    def with_coin_at_zero(dist: CoinDistribution) -> tuple[TrainingState, ...]:
        extra = TrainingState(agent=2, coin=0, label=-1, weight=Fraction(0))
        return (*real_states(dist), extra)

    monkeypatch.setattr(game, "training_states", with_coin_at_zero)
    monkeypatch.setattr(game, "policy_return", lambda *_: Fraction(1, 2))
    with pytest.raises(GameCheckFailed) as caught:
        check_game_matches_a8(4, [a8_coin_distribution(4, Fraction(1, 2))])
    message = str(caught.value)
    assert "goal policy does not always collect the coin" in message
    assert "cell 0" in message
