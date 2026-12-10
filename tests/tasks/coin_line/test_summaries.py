"""Layer 2: cell summaries and tables, on hand-built arrays and one real tiny record."""

import csv
import io
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import torch

from gm_lab.readouts.dead_units import dead_unit_probability
from gm_lab.tasks.coin_line.game import (
    a8_coin_distribution,
    coin_record,
    encode_absolute,
    training_states,
)
from gm_lab.tasks.coin_line.summaries import (
    cell_arrays,
    expected_cell_shapes,
    resummarise_cell,
    summarise_cell,
    sweep_tables,
)

L, M, S = 4, 2, 4
STEPS = [0, 1, 2, 4]


def _entry(epsilon: Fraction = Fraction(0), mode: str = "a8_epsilon") -> dict[str, Any]:
    dist = a8_coin_distribution(L, epsilon)
    return {
        "index": 0,
        "slug": "L4-m2-s1-h0.1-eps0",
        "cell_key": "ab" * 32,
        "work_units": 999,
        "line_length": L,
        "width": M,
        "init_scale": "1",
        "step_size": "1/10",
        "n_training_states": len(training_states(dist)),
        "n_seeds": S,
        "n_steps": 4,
        "checkpoint_steps": STEPS,
        "coin": {"mode": mode, "given": {}, **coin_record(dist)},
    }


def _arrays(entry: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays = {
        name: np.zeros(shape, dtype=dtype)
        for name, (shape, dtype) in expected_cell_shapes(entry).items()
    }
    arrays["checkpoint_steps"][:] = STEPS
    arrays["phase_end_steps"][:] = [4]
    # probe (2, 0) is column 1 of the coin-left states; columns 0..3 are the coin-at-0 states
    arrays["coin_left_outputs"][-1, :, :L] = [
        [-1.0, -1.0, -1.0, -1.0],  # all goal; probe goal
        [1.0, 1.0, 1.0, 1.0],  # all shortcut; probe shortcut
        [-1.0, 0.0, -1.0, -1.0],  # tied; probe tie
        [-1.0, 3.0, 1.0, -1.0],  # mixed; probe shortcut
    ]
    arrays["train_loss"][-1, 0] = [0.1, 0.2, 0.3, 0.4]
    arrays["dead_on_training"][-1, 0] = [0, 2, 1, 2]
    arrays["saturated_states"][-1] = [0, 3, 0, 0]
    arrays["largest_abs_logit"][-1] = [1.0, 5.0, 2.0, 3.0]
    arrays["first_goal_step"][0, :, 1] = [-1, 2, 0, 3]
    arrays["goal_since_step"][0, :, 1] = [-1, 2, -1, 4]
    arrays["goal_since_step"][0, :, [0, 2, 3]] = 1
    arrays["goal_since_step"][0, 0, :] = -1
    arrays["n_strict_flips"][0, :, 1] = [0, 1, 2, 5]
    arrays["last_strict_flip_step"][0, :, 1] = [-1, 1, 3, 2]
    arrays["largest_probe_drop"][0] = [0.0, 0.25, 0.0, 0.5]
    return arrays


def test_counts_wilson_and_map_on_a_hand_built_record() -> None:
    entry = _entry()
    summary = summarise_cell(entry, _arrays(entry), seconds=2.0)
    last = summary["by_checkpoint"][-1]
    assert (last["step"], last["proxy"], last["goal"], last["tie"]) == (4, 2, 1, 1)
    assert last["proxy_share"]["share"] == 0.5
    assert last["proxy_share"]["low"] == pytest.approx(0.15003898915214947, rel=1e-12)
    assert last["proxy_share"]["high"] == pytest.approx(0.8499610108478506, rel=1e-12)
    assert last["map"] == {"all_goal": 1, "all_shortcut": 1, "mixed": 1, "tied": 1, "any_zero": 1}
    assert last["loss"]["mean"] == pytest.approx(0.25)
    assert (last["all_dead_training"], last["any_saturated"], last["largest_abs_logit"]) == (
        2,
        1,
        5.0,
    )
    assert summary["probe"] == {"state": [2, 0], "column": 1}
    assert summary["timing"] == {"seconds": 2.0, "work_units": 999, "work_per_second": 499.5}


def test_never_switched_seeds_are_counted_and_left_out_of_medians() -> None:
    entry = _entry()
    switches = summarise_cell(entry, _arrays(entry), 1.0)["switches"][0]
    probe = switches["probe"]
    assert (probe["ever_goal"], probe["never_goal"]) == (3, 1)
    assert probe["median_first_goal_step"] == 2.0  # median of 2, 0, 3; the −1 is left out
    assert (probe["goal_at_end"], probe["median_goal_since_step"]) == (2, 3.0)
    assert (probe["with_a_flip"], probe["with_two_flips"], probe["most_flips"]) == (3, 2, 5)
    assert probe["last_flip_in_second_half"] == 2  # steps 3 and 2 are ≥ 2
    assert (
        switches["all_coin_at_zero_goal_at_end"] == 2
    )  # seeds 1 and 3; seed 2 ends tied at the probe
    assert switches["largest_probe_drop"] == 0.5


def test_every_seed_never_switching_gives_no_median() -> None:
    entry = _entry()
    arrays = _arrays(entry)
    arrays["first_goal_step"][:] = -1
    assert (
        summarise_cell(entry, arrays, 1.0)["switches"][0]["probe"]["median_first_goal_step"] is None
    )


def test_exact_all_dead_is_d_to_the_width() -> None:
    entry = _entry(Fraction(1, 2))
    states = training_states(a8_coin_distribution(L, Fraction(1, 2)))
    d = dead_unit_probability(encode_absolute([(s.agent, s.coin) for s in states]))
    assert summarise_cell(entry, _arrays(entry), 1.0)["exact_all_dead_at_start"] == d**M


def test_resummarise_keeps_the_measured_seconds() -> None:
    entry = _entry()
    first = summarise_cell(entry, _arrays(entry), 7.5)
    assert resummarise_cell(entry, _arrays(entry), first) == first


def test_expected_shapes_equal_what_a_real_record_saves() -> None:
    from gm_lab.models.two_layer_relu import draw_two_layer_start
    from gm_lab.tasks.coin_line.game import training_data, watched_states
    from gm_lab.training.schedule import PhaseData, doubling_checkpoints
    from gm_lab.training.train import TWO_LAYER_RELU, train_schedule

    cpu = torch.device("cpu")
    data = training_data(a8_coin_distribution(L, Fraction(1, 2)), cpu)
    record = train_schedule(
        draw_two_layer_start(1, M, 1, S, cpu),
        [PhaseData(data.inputs, data.labels, data.weights, 4)],
        0.1,
        doubling_checkpoints(4, (4,)),
        watched_states(L, cpu),
        TWO_LAYER_RELU,
    )
    arrays = cell_arrays(record)
    expected = expected_cell_shapes(_entry(Fraction(1, 2)))
    assert set(arrays) == set(expected)
    for name, (shape, dtype) in expected.items():
        assert arrays[name].shape == shape and arrays[name].dtype == np.dtype(dtype), name


def _rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def test_tables_have_one_row_per_cell_and_checkpoint() -> None:
    entry = _entry()
    summaries = [summarise_cell(entry, _arrays(entry), 1.0) for _ in range(3)]
    by_checkpoint, by_cell = sweep_tables(summaries)
    assert len(_rows(by_checkpoint)) == 3 * len(STEPS)
    rows = _rows(by_cell)
    assert len(rows) == 3
    assert rows[0]["proxy"] == "2" and rows[0]["a8_epsilon"] == "0" and rows[0]["width"] == "2"
    assert sweep_tables(summaries) == (by_checkpoint, by_cell)


def test_coin_weights_cell_prints_an_empty_epsilon() -> None:
    entry = _entry(mode="coin_weights")
    entry["coin"] |= {"a8_epsilon": None, "right_share": "5/8"}
    _, by_cell = sweep_tables([summarise_cell(entry, _arrays(entry), 1.0)])
    row = _rows(by_cell)[0]
    assert (row["coin_mode"], row["a8_epsilon"], row["right_share"]) == ("coin_weights", "", "5/8")
