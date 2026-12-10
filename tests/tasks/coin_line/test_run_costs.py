"""Layer 2: a cell's work, output size and memory, by hand."""

import io

import numpy as np

from gm_lab.tasks.coin_line.run_costs import (
    cell_output_bytes,
    cell_peak_tensor_bytes,
    cell_work_units,
)


def test_work_units_of_a_hand_computed_cell() -> None:
    # L = 8, ε > 0: 64 training states + 8 tracked rows; 1,024 seeds, 16,384 steps, width 128
    assert cell_work_units(1024, 16384, 128, 64, 8) == 1024 * 16384 * 128 * 72


def test_output_bytes_match_an_npz_of_the_documented_shapes() -> None:
    s, k, p, m, el = 16, 8, 1, 8, 4
    w = el * (el + 1) // 2
    shapes = {
        "checkpoint_steps": (k,),
        "phase_end_steps": (p,),
        "coin_left_outputs": (k, s, w),
        "train_loss": (k, p, s),
        "weight_norms": (k, s, 2),
        "dead_on_training": (k, p, s),
        "dead_on_corrective": (k, s),
        "largest_abs_logit": (k, s),
        "saturated_states": (k, s),
        "first_goal_step": (p, s, el),
        "goal_since_step": (p, s, el),
        "n_strict_flips": (p, s, el),
        "last_strict_flip_step": (p, s, el),
        "largest_probe_drop": (p, s),
        "final_u": (s, m, 3),
        "final_a": (s, m),
    }
    buffer = io.BytesIO()
    np.savez(buffer, **{name: np.zeros(shape) for name, shape in shapes.items()})  # type: ignore[arg-type]
    actual = len(buffer.getvalue())
    predicted = cell_output_bytes(n_seeds=s, n_steps=64, width=m, line_length=el)
    assert abs(predicted - actual) <= 0.1 * actual


def test_peak_memory_grows_with_seeds_and_width() -> None:
    small = cell_peak_tensor_bytes(16, 8, 16, 4)
    assert cell_peak_tensor_bytes(32, 8, 16, 4) == 2 * small
    assert cell_peak_tensor_bytes(16, 16, 16, 4) == 2 * small
