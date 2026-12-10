"""Layer 2: the batched full-batch trainer — seeds independent, checkpoints exact, phases global."""

from fractions import Fraction

import pytest
import torch

from gm_lab.models.two_layer_relu import TwoLayerWeights, draw_two_layer_start, two_layer_outputs
from gm_lab.tasks.coin_line.game import a8_coin_distribution, training_data, watched_states
from gm_lab.training.gradients import two_layer_gradient
from gm_lab.training.schedule import PhaseData, doubling_checkpoints
from gm_lab.training.train import TWO_LAYER_RELU, NonFiniteTraining, train_schedule

CPU = torch.device("cpu")
L = 4
WATCHED = watched_states(L, CPU)


def _phase(epsilon: Fraction, n_steps: int) -> PhaseData:
    data = training_data(a8_coin_distribution(L, epsilon), CPU)
    return PhaseData(data.inputs, data.labels, data.weights, n_steps)


def _train(start: TwoLayerWeights, phases: list[PhaseData], step_size: float = 0.1):  # noqa: ANN202
    total = sum(p.n_steps for p in phases)
    ends = tuple(int(sum(p.n_steps for p in phases[: i + 1])) for i in range(len(phases)))
    return train_schedule(
        start, phases, step_size, doubling_checkpoints(total, ends), WATCHED, TWO_LAYER_RELU
    )


def _slice(w: TwoLayerWeights, s: int) -> TwoLayerWeights:
    return TwoLayerWeights(u=w.u[s : s + 1].clone(), a=w.a[s : s + 1].clone())


def test_eight_seeds_trained_together_match_each_trained_alone() -> None:
    start = draw_two_layer_start(3, 8, 1, 8, CPU)
    together = _train(start, [_phase(Fraction(1, 2), 50)]).final_weights
    for s in range(8):
        alone = _train(_slice(start, s), [_phase(Fraction(1, 2), 50)]).final_weights
        assert torch.allclose(together.u[s : s + 1], alone.u, rtol=1e-12, atol=1e-14)
        assert torch.allclose(together.a[s : s + 1], alone.a, rtol=1e-12, atol=1e-14)


def test_zero_steps_returns_the_start() -> None:
    start = draw_two_layer_start(3, 8, 1, 4, CPU)
    phase = _phase(Fraction(0), 0)
    record = train_schedule(start, [phase], 0.1, (0,), WATCHED, TWO_LAYER_RELU)
    assert torch.equal(record.final_weights.u, start.u)
    assert torch.equal(record.coin_left_outputs[0], two_layer_outputs(start, WATCHED.coin_left))


def test_checkpoint_one_equals_one_hand_step() -> None:
    start = draw_two_layer_start(3, 8, 1, 4, CPU)
    phase = _phase(Fraction(1, 2), 4)
    record = _train(start, [phase])
    grad, _ = two_layer_gradient(start, phase.inputs, phase.labels, phase.weights)
    stepped = TwoLayerWeights(u=start.u - 0.1 * grad.u, a=start.a - 0.1 * grad.a)
    assert record.checkpoint_steps.tolist() == [0, 1, 2, 4]
    assert torch.allclose(
        record.coin_left_outputs[1],
        two_layer_outputs(stepped, WATCHED.coin_left),
        rtol=1e-13,
        atol=1e-15,
    )


def test_doubling_checkpoints_for_1024_and_16384_steps() -> None:
    assert doubling_checkpoints(1024, (1024,)) == (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    assert len(doubling_checkpoints(16384, (16384,))) == 16
    assert doubling_checkpoints(6, (3, 6)) == (0, 1, 2, 3, 4, 6)


def test_two_phases_equal_two_separate_runs_with_global_steps() -> None:
    start = draw_two_layer_start(9, 8, 1, 6, CPU)
    both = _train(start, [_phase(Fraction(0), 3), _phase(Fraction(1), 3)])
    first = _train(start, [_phase(Fraction(0), 3)])
    second = _train(first.final_weights, [_phase(Fraction(1), 3)])
    assert torch.equal(both.final_weights.u, second.final_weights.u)
    assert both.checkpoint_steps.tolist() == [0, 1, 2, 3, 4, 6]
    assert both.phase_end_steps.tolist() == [3, 6]
    # the second phase's tracker numbers steps globally: 3..6 instead of 0..3
    seen_second = second.first_goal_step[0]
    seen_both = both.first_goal_step[1]
    assert torch.equal(torch.where(seen_second >= 0, seen_second + 3, -1), seen_both)
    assert both.train_loss.shape == (6, 2, 6)


def test_training_twice_gives_identical_weights() -> None:
    start = draw_two_layer_start(3, 8, 1, 8, CPU)
    one = _train(start, [_phase(Fraction(1, 2), 20)]).final_weights
    two = _train(start, [_phase(Fraction(1, 2), 20)]).final_weights
    assert torch.equal(one.u, two.u) and torch.equal(one.a, two.a)


def test_every_trained_tensor_is_float64() -> None:
    record = _train(draw_two_layer_start(3, 2, 1, 4, CPU), [_phase(Fraction(1, 2), 8)])
    for name in (
        "coin_left_outputs",
        "train_loss",
        "weight_norms",
        "largest_abs_logit",
        "largest_probe_drop",
    ):
        assert getattr(record, name).dtype == torch.float64, name
    assert record.final_weights.u.dtype == torch.float64


def test_an_injected_nan_names_the_step_and_seed() -> None:
    start = draw_two_layer_start(3, 8, 1, 6, CPU)
    start.a[3, 0] = float("nan")
    with pytest.raises(NonFiniteTraining, match=r"step 0, seeds \[3\]"):
        _train(start, [_phase(Fraction(1, 2), 4)])


def test_record_shapes() -> None:
    record = _train(draw_two_layer_start(3, 2, 1, 5, CPU), [_phase(Fraction(1, 2), 8)])
    assert record.coin_left_outputs.shape == (5, 5, 10)
    assert record.first_goal_step.shape == (1, 5, L)
    assert record.largest_probe_drop.shape == (1, 5)
    assert record.dead_on_training.shape == (5, 1, 5)


def test_tracker_sees_the_output_after_the_last_update() -> None:
    start = draw_two_layer_start(3, 8, 1, 16, CPU)
    record = _train(start, [_phase(Fraction(1), 16)])
    final = two_layer_outputs(record.final_weights, WATCHED.coin_left[:L])
    ends_negative = final < 0
    since = record.goal_since_step[0]
    assert torch.equal(since >= 0, ends_negative)
    assert (since <= 16).all()
