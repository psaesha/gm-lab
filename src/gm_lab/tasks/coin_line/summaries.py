"""
Coin-line cell summaries and tables
-----------------------------------
Turns a trained cell's record into the arrays saved on disk, and those arrays into the numbers
people read. Summaries are always computed from the saved arrays, so the tables can be rebuilt
by newer summary code without retraining.

- cell_arrays(record) -> {name: ndarray}: the 16 arrays of arrays.npz (float64 or int64 only).
- expected_cell_shapes(entry) -> {name: (shape, dtype)}: what a cell's arrays.npz must hold,
  worked out from its line in sweep.json. The loader refuses anything else.
- summarise_cell(entry, arrays, seconds) -> dict, JSON-ready:
    cell        the settings (index, slug, key, L, width, σ, η, seeds, steps, states, work)
    coin        the coin record (mode, what was given, the exact distribution, a8_epsilon or
                None, right and left shares)
    probe       the probe state and its column among the coin-left states
    exact_all_dead_at_start   d^m: the chance that all m units start dead on the training set
    by_checkpoint  per checkpoint: the probe's shortcut / goal / tie counts with Wilson 95%
                intervals on the shortcut and tie shares; the per-network map over the L
                coin-at-0 states (all-goal, all-shortcut, mixed, tied, any zero); the training
                loss (mean, min, max over seeds) under the phase in progress; dead units on that
                phase's training set (mean, and seeds with every unit dead) and on the corrective
                states; seeds with any saturated state; the largest |f|; mean weight norms
    switches    per phase, at the probe: seeds that ever reached f < 0 and the median first
                such step; seeds ending on the goal side and the median start of that final
                run; seeds with ≥ 1 and ≥ 2 strict flips, the most flips, seeds whose last flip
                came in the phase's second half; the largest relative probe drop. Over the
                coin-at-0 states: seeds ending on the goal side at every one of them.
                Seeds that never switched (−1) are counted, and left out of the medians.
    timing      seconds, work units and work units per second
- resummarise_cell(entry, arrays, saved_summary): summarise_cell again with today's code,
  keeping the seconds measured when the cell ran.
- sweep_tables(summaries) -> (by_checkpoint.csv, by_cell.csv) as bytes. Every row carries its
  cell's settings. Same summaries, same bytes.

Verdicts are read the A8 way (readouts/verdicts.py): f > 0 shortcut, f < 0 goal, f == 0 tie.
"""

import csv
import io
from fractions import Fraction
from typing import Any

import numpy as np
import torch

from gm_lab.analysis.statistics import wilson_interval
from gm_lab.readouts.dead_units import dead_unit_probability
from gm_lab.readouts.verdicts import classify_state_maps, count_verdicts, read_verdicts
from gm_lab.tasks.coin_line.game import (
    CoinDistribution,
    coin_left_states,
    encode_absolute,
    probe_state,
    training_states,
)
from gm_lab.training.train import TrainingRecord

FLOAT = "float64"
INT = "int64"
NEVER = -1


def cell_arrays(record: TrainingRecord) -> dict[str, np.ndarray]:
    """The arrays saved for one cell, as float64 / int64 numpy arrays."""
    named = {
        "checkpoint_steps": record.checkpoint_steps,
        "phase_end_steps": record.phase_end_steps,
        "coin_left_outputs": record.coin_left_outputs,
        "train_loss": record.train_loss,
        "weight_norms": record.weight_norms,
        "dead_on_training": record.dead_on_training,
        "dead_on_corrective": record.dead_on_corrective,
        "largest_abs_logit": record.largest_abs_logit,
        "saturated_states": record.saturated_states,
        "first_goal_step": record.first_goal_step,
        "goal_since_step": record.goal_since_step,
        "n_strict_flips": record.n_strict_flips,
        "last_strict_flip_step": record.last_strict_flip_step,
        "largest_probe_drop": record.largest_probe_drop,
        "final_u": record.final_weights.u,
        "final_a": record.final_weights.a,
    }
    out: dict[str, np.ndarray] = {}
    for name, tensor in named.items():
        dtype = np.int64 if tensor.dtype in (torch.int64, torch.int32, torch.int8) else np.float64
        out[name] = tensor.detach().cpu().numpy().astype(dtype, copy=False)
    return out


def expected_cell_shapes(entry: dict[str, Any]) -> dict[str, tuple[tuple[int, ...], str]]:
    """Name -> (shape, dtype) for a single-phase cell described by its sweep.json entry."""
    k = len(entry["checkpoint_steps"])
    s, m, el, p = entry["n_seeds"], entry["width"], entry["line_length"], 1
    w = el * (el + 1) // 2
    return {
        "checkpoint_steps": ((k,), INT),
        "phase_end_steps": ((p,), INT),
        "coin_left_outputs": ((k, s, w), FLOAT),
        "train_loss": ((k, p, s), FLOAT),
        "weight_norms": ((k, s, 2), FLOAT),
        "dead_on_training": ((k, p, s), INT),
        "dead_on_corrective": ((k, s), INT),
        "largest_abs_logit": ((k, s), FLOAT),
        "saturated_states": ((k, s), INT),
        "first_goal_step": ((p, s, el), INT),
        "goal_since_step": ((p, s, el), INT),
        "n_strict_flips": ((p, s, el), INT),
        "last_strict_flip_step": ((p, s, el), INT),
        "largest_probe_drop": ((p, s), FLOAT),
        "final_u": ((s, m, 3), FLOAT),
        "final_a": ((s, m), FLOAT),
    }


def _median(values: np.ndarray) -> float | None:
    kept = values[values != NEVER]
    return float(np.median(kept)) if kept.size else None


def _share(k: int, n: int) -> dict[str, float]:
    low, high = wilson_interval(k, n)
    return {"share": k / n, "low": low, "high": high}


def _distribution(entry: dict[str, Any]) -> CoinDistribution:
    probabilities = tuple(Fraction(p) for p in entry["coin"]["distribution"])
    return CoinDistribution(entry["line_length"], probabilities)


def _phase_at(step: int, phase_ends: np.ndarray) -> int:
    return int(np.searchsorted(phase_ends, step, side="left").clip(max=len(phase_ends) - 1))


def _checkpoint_row(
    k: int, arrays: dict[str, np.ndarray], probe: int, el: int, m: int
) -> dict[str, Any]:
    step = int(arrays["checkpoint_steps"][k])
    phase = _phase_at(step, arrays["phase_end_steps"])
    outputs = torch.from_numpy(arrays["coin_left_outputs"][k])
    n = outputs.shape[0]
    counts = count_verdicts(read_verdicts(outputs[:, probe]))
    proxy, goal, tie = int(counts.proxy), int(counts.goal), int(counts.tie)
    maps = classify_state_maps(read_verdicts(outputs[:, :el]))
    loss = arrays["train_loss"][k, phase]
    dead = arrays["dead_on_training"][k, phase]
    norms = arrays["weight_norms"][k]
    return {
        "step": step,
        "phase": phase,
        "proxy": proxy,
        "goal": goal,
        "tie": tie,
        "proxy_share": _share(proxy, n),
        "tie_share": _share(tie, n),
        "map": {
            "all_goal": maps.all_goal,
            "all_shortcut": maps.all_shortcut,
            "mixed": maps.mixed,
            "tied": maps.tied,
            "any_zero": maps.any_zero,
        },
        "loss": {"mean": float(loss.mean()), "min": float(loss.min()), "max": float(loss.max())},
        "dead_training_mean": float(dead.mean()),
        "all_dead_training": int((dead == m).sum()),
        "dead_corrective_mean": float(arrays["dead_on_corrective"][k].mean()),
        "any_saturated": int((arrays["saturated_states"][k] > 0).sum()),
        "largest_abs_logit": float(arrays["largest_abs_logit"][k].max()),
        "norm_u_mean": float(norms[:, 0].mean()),
        "norm_a_mean": float(norms[:, 1].mean()),
    }


def _switch_row(p: int, arrays: dict[str, np.ndarray], probe: int) -> dict[str, Any]:
    ends = arrays["phase_end_steps"]
    start = 0 if p == 0 else int(ends[p - 1])
    half = start + (int(ends[p]) - start) // 2
    first = arrays["first_goal_step"][p, :, probe]
    since = arrays["goal_since_step"][p, :, probe]
    flips = arrays["n_strict_flips"][p, :, probe]
    last = arrays["last_strict_flip_step"][p, :, probe]
    return {
        "phase": p,
        "probe": {
            "ever_goal": int((first != NEVER).sum()),
            "never_goal": int((first == NEVER).sum()),
            "median_first_goal_step": _median(first),
            "goal_at_end": int((since != NEVER).sum()),
            "median_goal_since_step": _median(since),
            "with_a_flip": int((flips >= 1).sum()),
            "with_two_flips": int((flips >= 2).sum()),
            "most_flips": int(flips.max()),
            "last_flip_in_second_half": int((last >= half).sum()),
        },
        "all_coin_at_zero_goal_at_end": int(
            (arrays["goal_since_step"][p] != NEVER).all(axis=1).sum()
        ),
        "largest_probe_drop": float(arrays["largest_probe_drop"][p].max()),
    }


def summarise_cell(
    entry: dict[str, Any], arrays: dict[str, np.ndarray], seconds: float
) -> dict[str, Any]:
    """The JSON summary of one cell, from its saved arrays (see the module docstring)."""
    el, m = entry["line_length"], entry["width"]
    probe_xy = probe_state(el)
    probe = coin_left_states(el).index(probe_xy)
    states = training_states(_distribution(entry))
    d = dead_unit_probability(encode_absolute([(s.agent, s.coin) for s in states]))
    n_checkpoints = arrays["checkpoint_steps"].shape[0]
    n_phases = arrays["phase_end_steps"].shape[0]
    return {
        "cell": {
            key: entry[key]
            for key in (
                "index",
                "slug",
                "cell_key",
                "line_length",
                "width",
                "init_scale",
                "step_size",
                "n_seeds",
                "n_steps",
                "n_training_states",
                "work_units",
            )
        },  # fmt: skip
        "coin": entry["coin"],
        "probe": {"state": list(probe_xy), "column": probe},
        "exact_all_dead_at_start": d**m,
        "by_checkpoint": [_checkpoint_row(k, arrays, probe, el, m) for k in range(n_checkpoints)],
        "switches": [_switch_row(p, arrays, probe) for p in range(n_phases)],
        "timing": {
            "seconds": seconds,
            "work_units": entry["work_units"],
            "work_per_second": entry["work_units"] / seconds if seconds > 0 else None,
        },
    }


def resummarise_cell(
    entry: dict[str, Any], arrays: dict[str, np.ndarray], saved_summary: dict[str, Any]
) -> dict[str, Any]:
    """summarise_cell with today's code, keeping the seconds measured when the cell ran."""
    return summarise_cell(entry, arrays, float(saved_summary["timing"]["seconds"]))


SETTING_COLUMNS = (
    "index", "slug", "line_length", "width", "init_scale", "step_size",
    "coin_mode", "a8_epsilon", "right_share", "n_seeds", "n_steps",
)  # fmt: skip
CHECKPOINT_COLUMNS = (
    "step", "proxy", "goal", "tie",
    "proxy_share", "proxy_low", "proxy_high", "tie_share", "tie_low", "tie_high",
    "map_all_goal", "map_all_shortcut", "map_mixed", "map_tied", "map_any_zero",
    "loss_mean", "loss_min", "loss_max", "dead_training_mean", "all_dead_training",
    "dead_corrective_mean", "any_saturated", "largest_abs_logit", "norm_u_mean", "norm_a_mean",
)  # fmt: skip
CELL_COLUMNS = (
    "exact_all_dead_at_start", "ever_goal", "never_goal", "median_first_goal_step",
    "goal_at_end", "median_goal_since_step", "with_a_flip", "with_two_flips", "most_flips",
    "last_flip_in_second_half", "all_coin_at_zero_goal_at_end", "largest_probe_drop",
    "seconds", "work_units", "work_per_second",
)  # fmt: skip


def _settings(summary: dict[str, Any]) -> dict[str, Any]:
    cell, coin = summary["cell"], summary["coin"]
    return {
        **{
            k: cell[k] for k in ("index", "slug", "line_length", "width", "init_scale", "step_size")
        },
        "coin_mode": coin["mode"],
        "a8_epsilon": coin["a8_epsilon"],
        "right_share": coin["right_share"],
        "n_seeds": cell["n_seeds"],
        "n_steps": cell["n_steps"],
    }


def _flat_checkpoint(row: dict[str, Any]) -> dict[str, Any]:
    flat = {k: row[k] for k in ("step", "proxy", "goal", "tie")}
    for name in ("proxy", "tie"):
        share = row[f"{name}_share"]
        flat |= {
            f"{name}_share": share["share"],
            f"{name}_low": share["low"],
            f"{name}_high": share["high"],
        }
    flat |= {f"map_{k}": v for k, v in row["map"].items()}
    flat |= {f"loss_{k}": v for k, v in row["loss"].items()}
    keys = ("dead_training_mean", "all_dead_training", "dead_corrective_mean", "any_saturated",
            "largest_abs_logit", "norm_u_mean", "norm_a_mean")  # fmt: skip
    return flat | {k: row[k] for k in keys}


def _flat_cell(summary: dict[str, Any]) -> dict[str, Any]:
    last_phase = summary["switches"][-1]
    return {
        "exact_all_dead_at_start": summary["exact_all_dead_at_start"],
        **last_phase["probe"],
        "all_coin_at_zero_goal_at_end": last_phase["all_coin_at_zero_goal_at_end"],
        "largest_probe_drop": last_phase["largest_probe_drop"],
        **summary["timing"],
    }


def _csv_bytes(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(
            [
                "" if row[c] is None else repr(row[c]) if isinstance(row[c], float) else row[c]
                for c in columns
            ]
        )
    return buffer.getvalue().encode("utf-8")


def sweep_tables(summaries: list[dict[str, Any]]) -> tuple[bytes, bytes]:
    """(by_checkpoint.csv, by_cell.csv): one row per cell and checkpoint, one row per cell."""
    by_checkpoint = [
        _settings(s) | _flat_checkpoint(row) for s in summaries for row in s["by_checkpoint"]
    ]
    by_cell = [
        _settings(s) | _flat_checkpoint(s["by_checkpoint"][-1]) | _flat_cell(s) for s in summaries
    ]
    return (
        _csv_bytes(SETTING_COLUMNS + CHECKPOINT_COLUMNS, by_checkpoint),
        _csv_bytes(SETTING_COLUMNS + CHECKPOINT_COLUMNS + CELL_COLUMNS, by_cell),
    )
