"""
What a coin-line cell costs
---------------------------
Plain arithmetic on a cell's sizes, used to order cells cheapest first, to refuse configs
that would not fit in memory, and by the estimate command.

- cell_work_units: seeds × steps × width × (training states + L). The L extra rows are the
  coin-at-0 states the per-step tracker reads in the same forward pass.
- cell_output_bytes: the size of a cell's arrays.npz (8 bytes per number, plus a small
  allowance per array for the .npz headers).
- cell_peak_tensor_bytes: an upper bound on the largest working set: the biggest forward pass
  (training + watched + corrective rows) × seeds × width × 8 bytes, times the number of
  same-sized temporaries the forward and backward passes hold at once.
"""

from gm_lab.training.schedule import doubling_checkpoints

BYTES_PER_NUMBER = 8
SAME_SIZE_TEMPORARIES = 6
NPZ_OVERHEAD_PER_ARRAY = 300  # measured: about 263 bytes per array in a smoke cell
N_ARRAYS = 16


def cell_work_units(
    n_seeds: int, n_steps: int, width: int, n_training_states: int, line_length: int
) -> int:
    """Seeds × steps × width × (training states + L)."""
    return n_seeds * n_steps * width * (n_training_states + line_length)


def _n_coin_left(line_length: int) -> int:
    return line_length * (line_length + 1) // 2


def cell_output_bytes(
    n_seeds: int, n_steps: int, width: int, line_length: int, n_phases: int = 1
) -> int:
    """Bytes in the cell's arrays.npz."""
    k = len(doubling_checkpoints(n_steps, (n_steps,)))
    s, p, w, m, el = n_seeds, n_phases, _n_coin_left(line_length), width, line_length
    numbers = (
        k
        + p  # checkpoint_steps, phase_end_steps
        + k * s * w  # coin_left_outputs
        + k * p * s  # train_loss
        + k * s * 2  # weight_norms
        + k * p * s
        + k * s  # dead_on_training, dead_on_corrective
        + k * s * 2  # largest_abs_logit, saturated_states
        + 4 * p * s * el  # the four switch arrays
        + p * s  # largest_probe_drop
        + s * m * 3
        + s * m  # final_u, final_a
    )
    return numbers * BYTES_PER_NUMBER + N_ARRAYS * NPZ_OVERHEAD_PER_ARRAY


def cell_peak_tensor_bytes(
    n_seeds: int, width: int, n_training_states: int, line_length: int
) -> int:
    """Upper bound on the bytes of working tensors while training one cell."""
    rows = n_training_states + _n_coin_left(line_length) + line_length * line_length
    return SAME_SIZE_TEMPORARIES * rows * n_seeds * width * BYTES_PER_NUMBER
