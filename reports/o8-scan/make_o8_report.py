"""
Figures and numbers for the O8-scan report (read-only)
------------------------------------------------------
Rebuilds every figure and number in `reports/o8-scan/report.md` from the saved runs of the three
CUDA O8 scans (widths 8, 32 and 128) and the CPU width-8 scan. It never writes under `results/`.

What it reads:
- the `tables` folders (`by_checkpoint.csv`), made by the package on Colab from complete sweeps:
  the shortcut / goal / tie counts at every checkpoint for all 84 cells of each width;
- each cell's `arrays.npz`, through the package's folder sorter (`sort_cell_folders`): only
  verified folders are read. A cell with several verified copies (the width-128 sweep ran twice on
  Colab) must have identical arrays, or the script stops. A cell with no verified copy (its
  `arrays.npz` was lost in the Drive copy) is listed in `numbers.json` and left out of the
  per-network numbers; its counts still come from the tables.

What it writes, next to this file: `figures/*.png` and `numbers.json`.

Definitions used (all at the A8 probe (⌈L/2⌉, 0) unless said otherwise):
- shortcut share: networks with f > 0, over 1,024; tie: f exactly 0.
- switch time (b): the first step of the final unbroken run of f < 0 that lasts to step 16,384
  ("goal_since_step"); infinite if the network is not on the goal side at the end.
- first switch (a), O84's K*: the first step with f < 0 ("first_goal_step"), step 0 included.

Run from the repo root:
    uv run python reports/o8-scan/make_o8_report.py --results "<gm-lab>/results"
"""

import argparse
import csv
import io
import json
import logging
import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gm_lab.analysis.load_runs import sort_cell_folders  # noqa: E402
from gm_lab.core.run_folder import read_status  # noqa: E402
from gm_lab.core.sweep_folder import read_sweep_record  # noqa: E402

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
SWEEPS = {
    8: ("o8-scan-width-8-cuda", "396b956f9383"),
    32: ("o8-scan-width-32-cuda", "b1e84d35bb9f"),
    128: ("o8-scan-width-128-cuda", "a6835fee705c"),
}
CPU_WIDTH_8 = ("o8-scan-width-8", "c0430a512868")
N_STEPS = 16384
SIGMAS = (0.1, 0.3, 1.0)
LINES = (4, 8)
SMALL_EPS = 0.0501  # the small-ε range used for the power-law fit: ε in [0.005, 0.05]

# Reference palette (dataviz skill): first three categorical slots, and the blue ordinal ramp.
WIDTH_COLOURS = {8: "#257de0", 32: "#f47230", 128: "#00b894"}
EPS_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


# ---------------------------------------------------------------- reading


def cell_epsilon(row: dict) -> float:
    """A8's ε for a table row or sweep entry: right-share cells are μ_ε with ε = 2L(1−s)/(L−1)."""
    coin = row.get("coin", row)
    if coin.get("a8_epsilon") not in (None, ""):
        return float(Fraction(coin["a8_epsilon"]))
    line = int(row["line_length"])
    share = Fraction(coin["right_share"])
    return float(2 * line * (1 - share) / (line - 1))


def read_tables(results: Path, name: str, key: str) -> list[dict]:
    """by_checkpoint.csv rows of the one tables folder for this sweep."""
    folders = sorted((results / "coin_line" / "tables").glob(f"{name}-{key}-*"))
    if len(folders) != 1:
        raise RuntimeError(f"expected one tables folder for {name}-{key}, found {len(folders)}")
    with open(folders[0] / "by_checkpoint.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["eps"] = cell_epsilon(row)
        row["sigma"] = float(Fraction(row["init_scale"]))
    return rows


def load_arrays(folder: Path) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO((folder / "arrays.npz").read_bytes()), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def verified_cells(sweep_dir: Path) -> tuple[list[tuple[dict, Path]], list[dict]]:
    """(entry, folder) for each cell with a verified copy, and a record of the cells without one."""
    record = read_sweep_record(sweep_dir)
    found, missing = [], []
    for folders in sort_cell_folders(sweep_dir, record["cells"]):
        if not folders.verified:
            missing.append(
                {"slug": folders.entry["slug"], "damaged": [p.name for p in folders.damaged]}
            )
            continue
        hashes = {read_status(p).files["arrays.npz"] for p in folders.verified}
        if len(hashes) != 1:
            raise RuntimeError(f"{folders.entry['slug']}: verified copies have different arrays")
        found.append((folders.entry, folders.verified[0]))
    return found, missing


def per_network(entry: dict, arrays: dict[str, np.ndarray], probe_column: int) -> dict:
    """The per-network quantities the report uses, for one cell."""
    line = entry["line_length"]
    outputs = arrays["coin_left_outputs"]
    goal_since = arrays["goal_since_step"][0, :, probe_column].astype(float)
    goal_since[goal_since < 0] = np.inf
    first_goal = arrays["first_goal_step"][0, :, probe_column].astype(float)
    first_goal[first_goal < 0] = np.inf
    return {
        "L": line,
        "sigma": float(Fraction(entry["init_scale"])),
        "eps": cell_epsilon(entry),
        "slug": entry["slug"],
        "probe": outputs[:, :, probe_column],
        "coin_at_zero_end": outputs[-1, :, :line],
        "switch_b": goal_since,
        "switch_a": first_goal,
        "last_flip": arrays["last_strict_flip_step"][0, :, probe_column],
        "dead_corrective": arrays["dead_on_corrective"],
        "saturated": arrays["saturated_states"],
    }


def load_width(results: Path, width: int) -> tuple[list[dict], list[dict]]:
    name, key = SWEEPS[width]
    sweep_dir = results / "coin_line" / "sweeps" / name / key
    found, missing = verified_cells(sweep_dir)
    cells = []
    for entry, folder in found:
        probe_column = math.ceil(entry["line_length"] / 2) - 1
        cells.append(per_network(entry, load_arrays(folder), probe_column))
    logger.info(
        "width %d: %d cells read, %d without a verified copy", width, len(cells), len(missing)
    )
    return cells, missing


# ---------------------------------------------------------------- numbers


def median(values: np.ndarray) -> float:
    return float(np.median(values))


def switch_table(cells: list[dict]) -> list[dict]:
    """Per ε > 0 cell: goal share at the end, median and quartiles of switch time (b)."""
    rows = []
    for c in cells:
        if c["eps"] == 0:
            continue
        times = c["switch_b"]
        start_shortcut = c["probe"][0] > 0
        first = c["switch_a"][start_shortcut]
        rows.append(
            {
                "L": c["L"],
                "sigma": c["sigma"],
                "eps": c["eps"],
                "goal_at_end": float(np.isfinite(times).mean()),
                "median_b": median(times) if np.isfinite(times).mean() > 0.5 else math.inf,
                "q1_b": float(np.quantile(times, 0.25)),
                "q3_b": float(np.quantile(times, 0.75)),
                "median_a_started_shortcut": median(first)
                if np.isfinite(first).mean() > 0.5
                else math.inf,
                "o84_p_k_star_beyond_n": float((~np.isfinite(c["switch_a"])).mean()),
            }
        )
    return rows


def power_law_fits(rows: list[dict]) -> list[dict]:
    """Slope of log(median switch time) against log ε over ε in [0.005, 0.05], per (L, σ)."""
    fits = []
    for line in LINES:
        for sigma in SIGMAS:
            sub = [
                r for r in rows if r["L"] == line and r["sigma"] == sigma and r["eps"] <= SMALL_EPS
            ]
            eps = np.array([r["eps"] for r in sub])
            times = np.array([r["median_b"] for r in sub])
            slope, intercept = np.polyfit(np.log(eps), np.log(times), 1)
            fits.append(
                {
                    "L": line,
                    "sigma": sigma,
                    "n_eps": len(sub),
                    "slope": float(slope),
                    "eps_times_median_at_0.005": float(eps[0] * times[0]),
                    "eps_times_median_at_0.05": float(eps[-1] * times[-1]),
                }
            )
    return fits


def stuck_networks(cells: list[dict]) -> list[dict]:
    """ε > 0 cells: shortcut and tie counts at the end, and dead-on-corrective units by verdict."""
    out = []
    for c in cells:
        if c["eps"] == 0:
            continue
        end = c["probe"][-1]
        dead = c["dead_corrective"][-1]
        out.append(
            {
                "L": c["L"],
                "sigma": c["sigma"],
                "eps": c["eps"],
                "shortcut": int((end > 0).sum()),
                "tie": int((end == 0).sum()),
                "dead_units_shortcut": float(dead[end > 0].mean()) if (end > 0).any() else None,
                "dead_units_goal": float(dead[end < 0].mean()),
            }
        )
    return out


def stability(cells: list[dict]) -> dict:
    """How many probe verdicts changed in the last doubling of training (8,192 → 16,384)."""
    changed = sum(int((np.sign(c["probe"][-2]) != np.sign(c["probe"][-1])).sum()) for c in cells)
    late = sum(int((c["last_flip"] > N_STEPS // 2).sum()) for c in cells)
    total = sum(c["probe"].shape[1] for c in cells)
    return {
        "networks": total,
        "verdict_changed_8192_to_16384": changed,
        "last_flip_after_8192": late,
    }


def state_map(cells: list[dict]) -> dict:
    """ε > 0 cells pooled: the per-network map over all L coin-at-0 states at the end."""
    counts = {"all_goal": 0, "all_shortcut": 0, "mixed": 0, "other": 0, "networks": 0}
    probe_goal_not_all = 0
    shortcut_at_p1_among_mixed = 0
    for c in cells:
        if c["eps"] == 0:
            continue
        f = c["coin_at_zero_end"]
        all_goal, all_short = (f < 0).all(1), (f > 0).all(1)
        mixed = (f < 0).any(1) & (f > 0).any(1)
        counts["all_goal"] += int(all_goal.sum())
        counts["all_shortcut"] += int(all_short.sum())
        counts["mixed"] += int(mixed.sum())
        counts["other"] += int((~all_goal & ~all_short & ~mixed).sum())
        counts["networks"] += len(f)
        probe_goal_not_all += int(((c["probe"][-1] < 0) & ~all_goal).sum())
        shortcut_at_p1_among_mixed += int((f[mixed, 0] > 0).sum())
    counts["probe_goal_but_not_all_states_goal"] = probe_goal_not_all
    counts["mixed_with_shortcut_at_agent_next_to_coin"] = shortcut_at_p1_among_mixed
    return counts


def saturation(cells: list[dict]) -> list[dict]:
    return [
        {"slug": c["slug"], "networks_ever_saturated": int((c["saturated"].max(0) > 0).sum())}
        for c in cells
        if c["saturated"].max() > 0
    ]


def paired_rank_correlation(cells: list[dict]) -> list[dict]:
    """Same starts, different ε: Spearman correlation of switch time (b) at ε 0.005 vs 0.05."""

    def ranks(x: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(x))

    out = []
    for line in LINES:
        for sigma in SIGMAS:
            by_eps = {
                round(c["eps"], 6): c for c in cells if c["L"] == line and c["sigma"] == sigma
            }
            if 0.005 not in by_eps or 0.05 not in by_eps:
                continue
            a, b = by_eps[0.005]["switch_b"], by_eps[0.05]["switch_b"]
            both = np.isfinite(a) & np.isfinite(b)
            start = by_eps[0.05]["probe"][0]
            dead_at_start = by_eps[0.05]["dead_corrective"][0]
            ok = np.isfinite(b)
            out.append(
                {
                    "L": line,
                    "sigma": sigma,
                    "rho_switch_eps_0.005_vs_0.05": float(
                        np.corrcoef(ranks(a[both]), ranks(b[both]))[0, 1]
                    ),
                    "rho_switch_vs_start_probe_output": float(
                        np.corrcoef(ranks(b[ok]), ranks(start[ok]))[0, 1]
                    ),
                    "rho_switch_vs_dead_corrective_units_at_start": float(
                        np.corrcoef(ranks(b[ok]), ranks(dead_at_start[ok]))[0, 1]
                    ),
                }
            )
    return out


def peak_shortcut_share(cells: list[dict]) -> list[dict]:
    """ε in (0, 0.05]: the highest shortcut share at any checkpoint, and where it peaks."""
    out = []
    for c in cells:
        if not 0 < c["eps"] <= SMALL_EPS:
            continue
        share = (c["probe"] > 0).mean(1)
        k = int(np.argmax(share))
        out.append(
            {
                "L": c["L"],
                "sigma": c["sigma"],
                "eps": c["eps"],
                "start_share": float(share[0]),
                "peak_share": float(share[k]),
                "peak_checkpoint_index": k,
            }
        )
    return out


def cpu_gpu_agreement(results: Path) -> dict:
    """Width 8 run twice, on Colab's GPU and on the laptop CPU: how far apart are they?"""
    gpu_dir = results / "coin_line" / "sweeps" / SWEEPS[8][0] / SWEEPS[8][1]
    cpu_dir = results / "coin_line" / "sweeps" / CPU_WIDTH_8[0] / CPU_WIDTH_8[1]
    gpu, _ = verified_cells(gpu_dir)
    cpu = dict((e["slug"], f) for e, f in verified_cells(cpu_dir)[0])
    largest, sign_changes, integer_changes, values = 0.0, 0, 0, 0
    integer_arrays = ("first_goal_step", "goal_since_step", "n_strict_flips", "dead_on_corrective")
    for entry, folder in gpu:
        a, b = load_arrays(folder), load_arrays(cpu[entry["slug"]])
        x, y = a["coin_left_outputs"], b["coin_left_outputs"]
        largest = max(largest, float((np.abs(x - y) / np.maximum(1, np.abs(y))).max()))
        sign_changes += int((np.sign(x) != np.sign(y)).sum())
        values += x.size
        integer_changes += sum(int((a[n] != b[n]).sum()) for n in integer_arrays)
    return {
        "cells": len(gpu),
        "largest_relative_difference": largest,
        "outputs_compared": values,
        "sign_differences": sign_changes,
        "integer_readout_differences": integer_changes,
    }


# ---------------------------------------------------------------- figures

EPS_ZERO_X = 0.0022  # where ε = 0 sits on the log axis of Figure 1


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)


def final_rows(tables: dict[int, list[dict]], width: int, line: int, sigma: float) -> list[dict]:
    rows = [
        r
        for r in tables[width]
        if int(r["line_length"]) == line and r["sigma"] == sigma and int(r["step"]) == N_STEPS
    ]
    return sorted(rows, key=lambda r: r["eps"])


def figure_final_shares(tables: dict[int, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for i, line in enumerate(LINES):
        for j, sigma in enumerate(SIGMAS):
            ax = axes[i, j]
            style(ax)
            for width, colour in WIDTH_COLOURS.items():
                rows = final_rows(tables, width, line, sigma)
                x = [r["eps"] if r["eps"] > 0 else EPS_ZERO_X for r in rows]
                share = [float(r["proxy_share"]) for r in rows]
                low = [float(r["proxy_low"]) for r in rows]
                high = [float(r["proxy_high"]) for r in rows]
                ax.fill_between(x[1:], low[1:], high[1:], color=colour, alpha=0.15, linewidth=0)
                ax.plot(x[1:], share[1:], color=colour, linewidth=2, label=f"width {width}")
                ax.plot(x[:1], share[:1], "o", color=colour, markersize=8, markeredgecolor="white")
                if width == 8:
                    ties = [float(r["tie_share"]) for r in rows]
                    ax.plot(
                        x[1:], ties[1:], "--", color=colour, linewidth=1.5, label="ties, width 8"
                    )
            ax.set_xscale("log")
            ax.axvline(0.0035, color=MUTED, linewidth=0.8, linestyle=":")
            ax.set_xticks([EPS_ZERO_X, 0.005, 0.02, 0.1, 0.5])
            ax.set_xticklabels(["0", "0.005", "0.02", "0.1", "0.5"])
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"L = {line}, σ = {sigma:g}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel("share following the shortcut", fontsize=9, color=TEXT)
            if i == 1:
                ax.set_xlabel("corrective fraction ε", fontsize=9, color=TEXT)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="center right")
    fig.suptitle(
        "Shortcut share at the probe after 16,384 steps (η = 0.1, 1,024 networks per point;"
        " bands: Wilson 95%)",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_dynamics(tables: dict[int, list[dict]], path: Path) -> None:
    chosen = [0.005, 0.01, 0.02, 0.05, 0.2, 1.0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for i, sigma in enumerate((0.1, 1.0)):
        for j, width in enumerate(WIDTH_COLOURS):
            ax = axes[i, j]
            style(ax)
            for eps, colour in [(0.0, MUTED), *zip(chosen, EPS_RAMP, strict=True)]:
                rows = sorted(
                    (
                        r
                        for r in tables[width]
                        if int(r["line_length"]) == 4
                        and r["sigma"] == sigma
                        and abs(r["eps"] - eps) < 1e-12
                    ),
                    key=lambda r: int(r["step"]),
                )
                steps = [max(int(r["step"]), 0.5) for r in rows]
                share = [float(r["proxy_share"]) for r in rows]
                style_kw = {"linestyle": "--"} if eps == 0 else {}
                ax.plot(steps, share, color=colour, linewidth=2, label=f"ε = {eps:g}", **style_kw)
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 4, 64, 1024, 16384])
            ax.set_xticklabels(["0", "4", "64", "1,024", "16,384"])
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"width {width}, L = 4, σ = {sigma:g}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel("share following the shortcut", fontsize=9, color=TEXT)
            if i == 1:
                ax.set_xlabel("training step", fontsize=9, color=TEXT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="center right")
    fig.suptitle(
        "Shortcut first, goal later: shortcut share at the probe during training (1,024 networks)",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_switch_times(switch: dict[int, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    guide = np.array([0.005, 1.0])
    for i, line in enumerate(LINES):
        for j, sigma in enumerate(SIGMAS):
            ax = axes[i, j]
            style(ax)
            for width, colour in WIDTH_COLOURS.items():
                rows = sorted(
                    (
                        r
                        for r in switch[width]
                        if r["L"] == line and r["sigma"] == sigma and r["eps"] < 1
                    ),
                    key=lambda r: r["eps"],
                )
                eps = [r["eps"] for r in rows]
                ax.fill_between(
                    eps,
                    [max(r["q1_b"], 0.7) for r in rows],
                    [r["q3_b"] for r in rows],
                    color=colour,
                    alpha=0.15,
                    linewidth=0,
                )
                ax.plot(
                    eps,
                    [r["median_b"] for r in rows],
                    color=colour,
                    linewidth=2,
                    marker="o",
                    markersize=3,
                    label=f"width {width}",
                )
            ax.plot(guide, 1 / guide, color=MUTED, linestyle=":", linewidth=1.2, label="1/ε")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(0.7, 6000)
            ax.set_title(f"L = {line}, σ = {sigma:g}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel("switch time (steps)", fontsize=9, color=TEXT)
            if i == 1:
                ax.set_xlabel("corrective fraction ε", fontsize=9, color=TEXT)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(
        "Time to switch to the goal for good scales as 1/ε (median and quartiles over 1,024"
        " networks)",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_collapse(cells: dict[int, list[dict]], path: Path) -> None:
    chosen = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, width in zip(axes, WIDTH_COLOURS, strict=True):
        style(ax)
        for eps, colour in zip(chosen, EPS_RAMP, strict=True):
            match = [
                c
                for c in cells[width]
                if c["L"] == 4 and c["sigma"] == 0.1 and abs(c["eps"] - eps) < 1e-12
            ]
            times = np.sort(match[0]["switch_b"])
            finite = times[np.isfinite(times)]
            remaining = 1 - np.arange(1, len(finite) + 1) / len(times)
            ax.step(
                eps * finite,
                remaining,
                where="post",
                color=colour,
                linewidth=1.8,
                label=f"ε = {eps:g}",
            )
        ax.set_xlim(0, 20)
        ax.set_title(f"width {width}, L = 4, σ = 0.1", fontsize=9, color=TEXT)
        ax.set_xlabel("ε × training step", fontsize=9, color=TEXT)
    axes[0].set_ylabel("share not yet switched for good", fontsize=9, color=TEXT)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Rescaling time by ε puts every ε on one curve", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--results", type=Path, required=True, help="gm-lab's results folder")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    tables = {w: read_tables(args.results, *SWEEPS[w]) for w in SWEEPS}
    cells, missing, switch = {}, {}, {}
    for width in SWEEPS:
        cells[width], missing[width] = load_width(args.results, width)
        switch[width] = switch_table(cells[width])

    numbers = {
        "missing_raw_arrays": missing,
        "cpu_vs_gpu_width_8": cpu_gpu_agreement(args.results),
        "switch_times": switch,
        "power_law_fits": {w: power_law_fits(switch[w]) for w in SWEEPS},
        "stuck_networks": {w: stuck_networks(cells[w]) for w in SWEEPS},
        "stability": {w: stability(cells[w]) for w in SWEEPS},
        "state_map_eps_positive": {w: state_map(cells[w]) for w in SWEEPS},
        "saturation": {w: saturation(cells[w]) for w in SWEEPS},
        "paired_rank_correlation": {w: paired_rank_correlation(cells[w]) for w in SWEEPS},
        "peak_shortcut_share": {w: peak_shortcut_share(cells[w]) for w in SWEEPS},
    }
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    figure_final_shares(tables, figures / "fig1_final_shortcut_share.png")
    figure_dynamics(tables, figures / "fig2_shortcut_then_goal.png")
    figure_switch_times(switch, figures / "fig3_switch_time_vs_eps.png")
    figure_collapse(cells, figures / "fig4_collapse_eps_times_t.png")
    (HERE / "numbers.json").write_text(
        json.dumps(numbers, indent=1, default=lambda v: None if v != v else str(v)) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %s and %s", figures, HERE / "numbers.json")


if __name__ == "__main__":
    main()
