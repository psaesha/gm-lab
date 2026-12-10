"""Draw the TARA report's own figures from numbers already saved in reports/. Read-only on results.

- fig_coin_line.png: CoinRun (an image passed in, e.g. Langosco et al. 2022, Figure 1) beside a
  drawing of MAIS-A8's coin line: the common training game, the rare corrective game, and the
  test probe. The CoinRun image is third-party, so this figure is written where --coinrun-out
  says (keep it out of the repo); without --coinrun-image it is skipped.
- fig_results.png, three panels. (a) Median steps to switch to the goal for good against the
  corrective share ε, per width (reports/o8-scan/numbers.json). (b) The coin line: extra steps
  to switch after 8,192 shortcut-only steps, against a fresh start with weights of the same size
  (reports/lockin/numbers_scale_match.json). (c) MNIST: the paired change in digit share at the
  end of the same fix after patch-only or colour-only training (reports/mnist/numbers_history.json).

Run:
  uv run python reports/tara-report/make_report_figures.py \\
      [--coinrun-image <png> --coinrun-out <png>]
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
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

REPORTS = Path(__file__).resolve().parents[1]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical pair; every series is direct-labelled
WIDTH_SHADES = {8: "#7fd6c2", 32: "#00a383", 128: "#005c48"}  # one hue, light to dark by width
COIN, AGENT, CELL = "#f2a600", "#257de0", "#f4f4f2"
MODELS = (("relu-m8", "width 8"), ("relu-m32", "width 32"), ("relu-m128", "width 128"),
          ("linear-m8", "linear"))  # fmt: skip


def style_axes(ax: Axes) -> None:
    """Quiet grid and spines, text in the text colour."""
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=8)


def draw_line_game(ax: Axes, y: float, agent: int, coin: int, label: str, note: str) -> None:
    """One row of the coin line (cells 0..4): agent, coin, and the two rules' moves."""
    for cell in range(5):
        ax.add_patch(Rectangle((cell, y), 0.92, 0.92, facecolor=CELL, edgecolor=MUTED, lw=0.8))
        if y < 1:  # cell numbers under the bottom row only
            ax.text(cell + 0.46, y - 0.18, str(cell), ha="center", va="center", fontsize=7,
                    color=MUTED)  # fmt: skip
    ax.add_patch(Circle((coin + 0.46, y + 0.46), 0.2, facecolor=COIN, edgecolor="#b07800"))
    ax.add_patch(Circle((agent + 0.46, y + 0.46), 0.27, facecolor=AGENT, edgecolor="white"))
    moves = (
        ((1, TEXT, "both rules", 0.46),)
        if coin > agent
        else ((1, ORANGE, "shortcut", 0.46), (-1, BLUE, "goal", 0.46))
    )
    for direction, colour, name, dy in moves:
        start = agent + 0.46 + 0.3 * direction
        ax.add_patch(
            FancyArrowPatch(
                (start, y + dy),
                (start + 0.6 * direction, y + dy),
                arrowstyle="-|>",
                mutation_scale=9,
                color=colour,
                lw=1.6,
            )
        )
        ax.text(start + 0.3 * direction, y + 1.0, name, fontsize=7, color=colour, va="bottom",
                ha="center", weight="bold")  # fmt: skip
    ax.text(-0.25, y + 0.62, label, fontsize=8.5, color=TEXT, ha="right", va="center",
            weight="bold")  # fmt: skip
    ax.text(-0.25, y + 0.25, note, fontsize=7.5, color=MUTED, ha="right", va="center")


def draw_coin_line(ax: Axes) -> None:
    """Right panel: the three kinds of game on A8's coin line (L = 4)."""
    draw_line_game(ax, 3.0, 1, 4, "most training games", "coin at the right end: rules agree")
    draw_line_game(ax, 1.6, 3, 1, "rare training games (share ε)", "coin elsewhere: rules differ")
    draw_line_game(ax, 0.2, 2, 0, "test: the probe", "coin at cell 0, never seen in training")
    ax.set_xlim(-3.9, 5.6)
    ax.set_ylim(-0.3, 4.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(c) MAIS-A8's coin line: the same failure, small enough to check exactly",
                 fontsize=9.5, color=TEXT, loc="left")  # fmt: skip


def draw_fig_coin_line(coinrun_image: Path, out: Path) -> None:
    """CoinRun beside the coin line."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.3), width_ratios=(1.05, 1))
    image = plt.imread(coinrun_image)
    left.imshow(image[: int(image.shape[0] * 0.89)])  # drop the empty black strip at the bottom
    left.axis("off")
    left.set_title("(a) CoinRun training: coin at the end      (b) test: coin moved, agent "
                   "runs past", fontsize=9.5, color=TEXT, loc="left")  # fmt: skip
    draw_coin_line(right)
    fig.text(0.01, 0.02, "CoinRun screenshots: Langosco et al. 2022, Figure 1. Right: the agent "
             "(blue) and coin (yellow); arrows show the move each rule picks.", fontsize=7,
             color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def draw_coin_line_history(ax: Axes) -> None:
    """Left: extra steps to switch caused by the shortcut history (base: same-size fresh start)."""
    rows = {r["model"]: r for r in json.loads((REPORTS / "lockin" / "numbers_scale_match.json")
                                              .read_text()) if r["prefix"] == 8192}  # fmt: skip
    names = [
        f"{name}\n{rows[key]['prefix_slower_than_matched']} slower,"
        f"\n{rows[key]['prefix_faster_than_matched']} faster"
        for key, name in MODELS
    ]
    cost = [float(rows[key]["prefix_minus_matched"]) for key, _ in MODELS]
    ax.bar(names, cost, color=[*WIDTH_SHADES.values(), MUTED], width=0.55)
    for i in range(len(MODELS)):
        ax.text(i, cost[i] + 0.6, f"+{cost[i]:.0f}", ha="center", fontsize=9, color=TEXT)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(0, 25)
    ax.set_ylabel("extra steps to switch to the goal\n(median, same 1,024 networks)", fontsize=8.5,
                  color=TEXT)  # fmt: skip
    ax.set_title("(b) Coin line: what 8,192 shortcut-only steps\ncost the fix, vs a same-size "
                 "fresh start", fontsize=9.5, color=TEXT, loc="left")  # fmt: skip
    style_axes(ax)
    ax.tick_params(axis="x", length=0, labelsize=8)


def draw_mnist_history(ax: Axes) -> None:
    """Right: paired change in end digit share after a shortcut-only phase, patch vs colour."""
    history = json.loads((REPORTS / "mnist" / "numbers_history.json").read_text())
    series = (
        ("patch", "patch shortcut", BLUE, "o"),
        ("colour", "background-colour shortcut", ORANGE, "s"),
    )
    for key, name, colour, marker in series:
        rows = history[key]
        x = np.array([float(r["prefix"]) for r in rows])
        y = np.array([float(r["end_digit_share_change_pp"]) for r in rows])
        se = np.array([float(r["end_digit_share_change_se"]) for r in rows])
        ax.errorbar(x, y, yerr=2 * se, color=colour, marker=marker, markersize=6, linewidth=2,
                    capsize=3)  # fmt: skip
        ax.annotate(name, (x[-1], y[-1]), xytext=(-6, 11 if y[-1] > 0 else -12),
                    textcoords="offset points", ha="right", fontsize=8, color=TEXT)  # fmt: skip
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 2048, 8192, 32768], ["512", "2,048", "8,192", "32,768"])
    ax.set_xlabel("shortcut-only steps before the same fix", fontsize=8.5, color=TEXT)
    ax.set_ylabel("change in digit share after the fix\n(points, ±2 SE, 1,024 networks)",
                  fontsize=8.5, color=TEXT)  # fmt: skip
    ax.set_ylim(-0.6, 0.3)
    ax.set_title("(c) MNIST: a cost only when shortcut-only\ntraining erodes the digit",
                 fontsize=9.5, color=TEXT, loc="left")  # fmt: skip
    style_axes(ax)


def draw_switch_times(ax: Axes) -> None:
    """Median steps to switch to the goal for good against ε, one line per width (log-log)."""
    switch = json.loads((REPORTS / "o8-scan" / "numbers.json").read_text())["switch_times"]
    for width, colour in WIDTH_SHADES.items():
        rows = sorted(
            (r for r in switch[str(width)] if r["L"] == 4 and abs(r["sigma"] - 0.1) < 1e-9
             and r["eps"] <= 0.2),
            key=lambda r: r["eps"],
        )  # fmt: skip
        eps = np.array([r["eps"] for r in rows])
        steps = np.array([float(r["median_b"]) for r in rows])
        ax.plot(eps, steps, color=colour, marker="o", markersize=5, linewidth=2)
        ax.annotate(f"width {width}", (eps[-1], steps[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.004, 0.75)
    ax.set_xlabel("corrective share ε", fontsize=8.5, color=TEXT)
    ax.set_ylabel("median steps to switch to the goal\n(1,024 networks each)", fontsize=8.5,
                  color=TEXT)  # fmt: skip
    ax.set_title("(a) Halve the corrective data,\ndouble the training", fontsize=9.5, color=TEXT,
                 loc="left")  # fmt: skip
    style_axes(ax)
    ax.grid(True, which="major", axis="x", color=GRID, linewidth=0.8)


def draw_fig_results(out: Path) -> None:
    """The three result panels in one row."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), width_ratios=(1, 1, 1.1))
    draw_switch_times(axes[0])
    draw_coin_line_history(axes[1])
    draw_mnist_history(axes[2])
    fig.text(0.01, 0.015, "Coin line: L = 4, starting scale 0.1, step 0.1; (b) fix = 2,048 steps "
             "at ε = 0.05. MNIST: one hidden layer of 64, SGD step 0.1, fix = 8,192 steps at "
             "ε = 0.02. Every comparison uses the same starting networks.", fontsize=7,
             color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    """Draw the results figure here, and the CoinRun figure where asked."""
    parser = argparse.ArgumentParser(description="Draw the TARA report's figures.")
    parser.add_argument("--coinrun-image", type=Path)
    parser.add_argument("--coinrun-out", type=Path)
    args = parser.parse_args()
    draw_fig_results(Path(__file__).parent / "figures" / "fig_results.png")
    if args.coinrun_image:
        if args.coinrun_out is None:
            parser.error("--coinrun-out is required with --coinrun-image")
        draw_fig_coin_line(args.coinrun_image, args.coinrun_out)


if __name__ == "__main__":
    main()
