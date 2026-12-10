"""Rebuild the shortcut-first ("lock-in") figure and numbers from the saved runs. Read-only.

The runs (2026-12-10, `1D/coinrun.py`, laptop CPU, float64): MAIS-A8 coin line, L = 4, initial
scale 0.1, step 0.1, 1,024 paired networks per model (seed 0). Each run trains a shortcut-only
phase of P steps (P = 0 means none), then the same fix: 2,048 steps at eps = 0.05. Models:
two-layer ReLU at widths 8, 32 and 128, and the linear model.

Each network's switch time is counted from the start of the fix, from the script's exact
per-step record of the last step the probe was not on the goal side ("switch for good"; a
network not on the goal side at the end has none). The paired change for prefix P is, per
network that switched in both runs, its switch time after the prefix minus its switch time with
no prefix (same starting weights, same fix).

The scale-matched runs (same day, same script) separate the two things a prefix changes: the
size of the weights and their direction. Each starts the same fix from the network's own
starting weights, scaled so the mean weight norm equals the norm after a P-step prefix, with no
shortcut training. Their paired change against no prefix is drawn beside the prefix runs'.

Writes `numbers.json`, `numbers_scale_match.json`, `figures/fig_lockin.png` and
`figures/fig_scale_match.png` next to this file.

Run:
  uv run python reports/lockin/make_lockin_figure.py --results "<gm-lab>/results"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

MODELS = {
    "relu-m8": "width 8",
    "relu-m32": "width 32",
    "relu-m128": "width 128",
    "linear-m8": "linear model",
}
PREFIXES = (0, 64, 128, 256, 512, 2048, 8192)
# Reference palette (dataviz skill): the O8 report's width colours; the linear model is the
# neutral reference line.
COLOURS = {
    "relu-m8": "#257de0",
    "relu-m32": "#f47230",
    "relu-m128": "#00b894",
    "linear-m8": "#191919",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def switch_from_fix(folder: Path, prefix: int) -> np.ndarray:
    """Per network: steps from the fix's start to the switch for good (NaN if none).

    Refuses a run that is not complete or whose phases are not the expected schedule.
    """
    status = (folder / "status.txt").read_text().strip()
    if status != "complete":
        raise RuntimeError(f"{folder} is {status!r}, not complete")
    config = json.loads((folder / "config.json").read_text())
    expected = [[0.0, prefix], [0.05, 2048]] if prefix else [[0.05, 2048]]
    if config["custom_phases"] != expected:
        raise RuntimeError(f"{folder}: phases {config['custom_phases']}, expected {expected}")
    steps = np.load(folder / "custom_history.npz")["sustained_switch_steps"].astype(float)
    return np.where(steps >= 0, np.maximum(steps - prefix, 0.0), np.nan)


def collect(root: Path) -> list[dict[str, object]]:
    """One row per model and prefix: quartiles, never-switch counts, paired change vs P = 0."""
    rows: list[dict[str, object]] = []
    for model in MODELS:
        base = switch_from_fix(root / f"{model}-P0", 0)
        for prefix in PREFIXES:
            t = switch_from_fix(root / f"{model}-P{prefix}", prefix)
            both = ~np.isnan(t) & ~np.isnan(base)
            diff = t[both] - base[both]
            quartiles = np.percentile(t[~np.isnan(t)], [25, 50, 75])
            rows.append(
                {
                    "model": model,
                    "prefix": prefix,
                    "n_networks": len(t),
                    "never_switch": int(np.isnan(t).sum()),
                    "switch_q25_median_q75": [float(x) for x in quartiles],
                    "paired_median_change": float(np.median(diff)),
                    "paired_slower": int((diff > 0).sum()),
                    "paired_faster": int((diff < 0).sum()),
                    "newly_never_switch_vs_p0": int((np.isnan(t) & ~np.isnan(base)).sum()),
                    "newly_switch_vs_p0": int((~np.isnan(t) & np.isnan(base)).sum()),
                }
            )
    return rows


def paired_change(after: np.ndarray, before: np.ndarray) -> tuple[float, int, int]:
    """Median of after − before over networks switching in both; counts slower and faster."""
    both = ~np.isnan(after) & ~np.isnan(before)
    diff = after[both] - before[both]
    return float(np.median(diff)), int((diff > 0).sum()), int((diff < 0).sum())


def collect_scale(lock_root: Path, scale_root: Path) -> list[dict[str, object]]:
    """Per model and P > 0: paired change vs no prefix, after the prefix or a matched start."""
    rows: list[dict[str, object]] = []
    for model in MODELS:
        base = switch_from_fix(lock_root / f"{model}-P0", 0)
        for prefix in PREFIXES[1:]:
            after_prefix = switch_from_fix(lock_root / f"{model}-P{prefix}", prefix)
            folder = scale_root / f"{model}-P{prefix}"
            matched = switch_from_fix(folder, 0)
            sigma = float(json.loads((folder / "config.json").read_text())["init_scale"])
            history_cost, slower, faster = paired_change(after_prefix, matched)
            rows.append(
                {
                    "model": model,
                    "prefix": prefix,
                    "matched_init_scale": sigma,
                    "prefix_change_vs_p0": paired_change(after_prefix, base)[0],
                    "matched_change_vs_p0": paired_change(matched, base)[0],
                    "prefix_minus_matched": history_cost,
                    "prefix_slower_than_matched": slower,
                    "prefix_faster_than_matched": faster,
                    "never_switch_prefix": int(np.isnan(after_prefix).sum()),
                    "never_switch_matched": int(np.isnan(matched).sum()),
                }
            )
    return rows


def x_position(prefix: int) -> float:
    """Log2 axis for P > 0; P = 0 sits two doublings left of 64, across a marked gap."""
    return 4.0 if prefix == 0 else float(np.log2(prefix))


def plot_series(ax: Axes, xs: list[float], ys: list[float], colour: str, dashed: bool) -> None:
    """A line with dot markers; the 'none'-to-64 segment is dotted because the axis has a gap."""
    ax.plot(xs[:2], ys[:2], color=colour, linewidth=1, linestyle=":")
    ax.plot(xs[1:], ys[1:], color=colour, linewidth=2, linestyle="--" if dashed else "-")
    ax.plot(xs, ys, "o", color=colour, markersize=6, markeredgecolor="white", markeredgewidth=1.5)


def style_axes(ax: Axes) -> None:
    """Recessive grid and spines, text-coloured tick labels."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)


def draw(rows: list[dict[str, object]], out: Path) -> None:
    """Left: paired median change in switch time. Right: width-8 networks that never switch."""
    ticks = list(PREFIXES)
    tick_x = [x_position(p) for p in ticks]
    tick_labels = [f"{p:,}" if p else "none" for p in ticks]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.6, 1]}
    )

    for model, label in MODELS.items():
        mine = [r for r in rows if r["model"] == model]
        xs = [x_position(int(str(r["prefix"]))) for r in mine]
        ys = [float(str(r["paired_median_change"])) for r in mine]
        plot_series(left, xs, ys, COLOURS[model], dashed=model.startswith("linear"))
        left.annotate(
            f"{label}  {ys[-1]:+.0f}",
            (xs[-1], ys[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    left.axhline(0, color=MUTED, linewidth=1)
    left.text(4.1, 1.5, "no change", fontsize=8, color=MUTED)
    left.text(4.1, 21, "slower after the shortcut phase ↑", fontsize=8, color=MUTED)
    left.text(4.1, -52, "faster ↓", fontsize=8, color=MUTED)
    left.set_xticks(tick_x, tick_labels)
    left.set_xlim(3.6, 15.6)
    left.set_ylim(-55, 25)
    left.set_xlabel("shortcut-only steps before the fix", fontsize=9, color=TEXT)
    left.set_ylabel(
        "median change in steps to switch\n(same networks, vs no shortcut phase)",
        fontsize=9,
        color=TEXT,
    )
    left.set_title(
        "Shortcut first, then the same fix: does the fix slow down?",
        fontsize=10,
        color=TEXT,
        loc="left",
    )

    width8 = [r for r in rows if r["model"] == "relu-m8"]
    xs = [x_position(int(str(r["prefix"]))) for r in width8]
    ys = [float(str(r["never_switch"])) for r in width8]
    newly = int(str(width8[-1]["newly_never_switch_vs_p0"]))
    freed = int(str(width8[-1]["newly_switch_vs_p0"]))
    plot_series(right, xs, ys, COLOURS["relu-m8"], dashed=False)
    for x, y in ((xs[0], ys[0]), (xs[-1], ys[-1])):
        right.annotate(
            f"{y:.0f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5
        )
    right.text(
        4.0,
        60,
        f"after 8,192 shortcut steps: {newly} networks newly stuck,\n"
        f"{freed} newly freed (same networks as 'none')\n"
        "widths 32 and 128, linear: 0 stuck at every length",
        fontsize=7.5,
        color=MUTED,
    )
    right.set_xticks(tick_x, tick_labels, fontsize=7)
    right.set_xlim(3.6, 13.6)
    right.set_ylim(0, 200)
    right.set_xlabel("shortcut-only steps before the fix", fontsize=9, color=TEXT)
    right.set_ylabel("networks of 1,024", fontsize=9, color=TEXT)
    right.set_title("Width 8: never switch within the fix", fontsize=10, color=TEXT, loc="left")

    for ax in (left, right):
        style_axes(ax)
    fig.text(
        0.01,
        0.01,
        "Coin line (MAIS-A8), L = 4, initial scale 0.1, step 0.1; fix = 2,048 steps at ε = 0.05; "
        "1,024 paired networks per model. Dotted segment: axis gap between 'none' and 64.",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def draw_scale(rows: list[dict[str, object]], out: Path) -> None:
    """One panel per model: change after the prefix vs change from a same-size fresh start."""
    ticks = list(PREFIXES[1:])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, (model, label) in zip(axes, MODELS.items(), strict=True):
        mine = [r for r in rows if r["model"] == model]
        xs = [x_position(int(str(r["prefix"]))) for r in mine]
        for key, name, dashed in (
            ("prefix_change_vs_p0", "after the shortcut phase", False),
            ("matched_change_vs_p0", "fresh start, same weight size", True),
        ):
            ys = [float(str(r[key])) for r in mine]
            ax.plot(
                xs,
                ys,
                color=COLOURS[model],
                linewidth=2,
                linestyle="--" if dashed else "-",
                label=name,
            )
            ax.plot(xs, ys, "o", color=COLOURS[model], markersize=5, markeredgecolor="white")
        last = mine[-1]
        cost = float(str(last["prefix_minus_matched"]))
        ax.text(
            x_position(64),
            14,
            f"shortcut history costs {cost:+.0f} step{'' if round(abs(cost)) == 1 else 's'}\n"
            f"never switch: {last['never_switch_prefix']} vs {last['never_switch_matched']}",
            fontsize=7.5,
            color=MUTED,
        )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks([x_position(p) for p in ticks], [f"{p:,}" for p in ticks], fontsize=7)
        ax.set_xlim(5.6, 13.6)
        ax.set_ylim(-75, 25)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("shortcut-only steps", fontsize=8.5, color=TEXT)
        style_axes(ax)
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=TEXT)
    axes[0].set_ylabel(
        "median change in steps to switch\n(same networks, vs no shortcut phase)",
        fontsize=9,
        color=TEXT,
    )
    fig.suptitle(
        "Solid: after the shortcut phase.  Dashed: no shortcut phase, weights scaled to the same "
        "size.  The gap is the cost of the shortcut history itself.",
        fontsize=9,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.text(
        0.01,
        0.01,
        "Coin line (MAIS-A8), L = 4, step 0.1; fix = 2,048 steps at ε = 0.05; 1,024 paired nets."
        " Text: after 8,192 shortcut steps vs the same-size fresh start.",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    """Read the runs, write the numbers and both figures next to this file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", required=True, help="the gm-lab results folder")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    lock_root = Path(args.results) / "coin_line" / "lockin-20261210"
    rows = collect(lock_root)
    (here / "numbers.json").write_text(json.dumps(rows, indent=1))
    draw(rows, here / "figures" / "fig_lockin.png")
    scale_root = Path(args.results) / "coin_line" / "scale-match-20261210"
    scale_rows = collect_scale(lock_root, scale_root)
    (here / "numbers_scale_match.json").write_text(json.dumps(scale_rows, indent=1))
    draw_scale(scale_rows, here / "figures" / "fig_scale_match.png")


if __name__ == "__main__":
    main()
