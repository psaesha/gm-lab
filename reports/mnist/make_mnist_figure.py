"""Rebuild the MNIST planted-shortcut figure and numbers from one saved run. Read-only.

The run (2026-12-09, `mnist/mnist_shortcut.py`, Colab L4, float32): 1,024 one-hidden-layer networks
of width 64, plain SGD (step 0.1, batches of 128 shared by all networks). Each training image
carries a 4x4 white patch whose position encodes the label; on a share eps of images it points to
a wrong digit. The test images always carry a wrong patch, so a network labelling one by its digit
follows the goal and by its patch the shortcut.

Two experiments: "rarity" trains 8,192 steps at each eps; "prefix" trains P patch-only steps
(eps = 0), then the same fix of 8,192 steps at eps = 0.02 (every schedule's fix sees the same
batches). The figure plots the mean share of conflicting test images labelled by the digit.

Writes `numbers.json` and `figures/fig_mnist.png` next to this file.

With --colour-run (a run of the same script with the background-colour shortcut, 2026-12-10: each
image's background takes one of ten colours, one per label, instead of the patch) it also writes
`numbers_history.json` and `figures/fig_mnist_history.png`: for each shortcut, how much the digit
is read at the end of the shortcut-only phase, and the paired change at the end of the same fix
against no shortcut-only phase (every schedule starts from the same networks).

Run:
  uv run python reports/mnist/make_mnist_figure.py --run "<gm-lab>/results/mnist/<patch run>" \
      [--colour-run "<gm-lab>/results/mnist/<background run>"]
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

RARITY_EPS = (0.1, 0.05, 0.02, 0.01, 0.005)
PREFIXES = (0, 512, 2048, 8192, 32768)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SHORTCUT_COLOURS = {"patch": "#257de0", "colour": "#f47230"}  # validated pair; both direct-labelled
SHORTCUT_MARKERS = {"patch": "o", "colour": "s"}


def load_schedule(run: Path, name: str) -> dict[str, np.ndarray]:
    """One schedule's saved readouts; refuses a run that is not complete."""
    status = (run / "status.txt").read_text().strip()
    if status != "complete":
        raise RuntimeError(f"{run} is {status!r}, not complete")
    with np.load(run / f"{name}.npz") as z:
        return {key: z[key] for key in z.files}


def fix_curve(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Steps since the fix began, and the mean digit share at each readout of the fix."""
    start = int(arrays["final_phase_start"])
    in_fix = arrays["steps"] >= start
    return arrays["steps"][in_fix] - start, arrays["goal_share"][in_fix].mean(1)


def at_step(arrays: dict[str, np.ndarray], step: int, key: str) -> float:
    """Mean over networks of one readout at an absolute step."""
    index = int(np.flatnonzero(arrays["steps"] == step)[0])
    return float(arrays[key][index].mean())


def digit_side_at(arrays: dict[str, np.ndarray], fix_step: int) -> int:
    """How many networks label more conflicting images by the digit than by the patch."""
    index = int(np.flatnonzero(arrays["steps"] == int(arrays["final_phase_start"]) + fix_step)[0])
    return int((arrays["goal_share"][index] > arrays["patch_share"][index]).sum())


def collect(run: Path) -> dict[str, list[dict[str, float | int]]]:
    """The numbers the report quotes, per eps and per patch-only prefix."""
    rarity = []
    for eps in RARITY_EPS:
        a = load_schedule(run, f"rarity-eps{eps}")
        end = int(a["steps"][-1])
        rarity.append(
            {
                "eps": eps,
                "digit_share_end": at_step(a, end, "goal_share"),
                "patch_share_end": at_step(a, end, "patch_share"),
                "clean_acc_end": at_step(a, end, "clean_acc"),
                "digit_side_end": digit_side_at(a, end),
            }
        )
    prefix = []
    for p in PREFIXES:
        a = load_schedule(run, f"prefix-P{p}-eps0.02")
        start, end = int(a["final_phase_start"]), int(a["steps"][-1])
        prefix.append(
            {
                "prefix": p,
                "clean_acc_fix_start": at_step(a, start, "clean_acc"),
                "patch_share_fix_start": at_step(a, start, "patch_share"),
                "digit_side_at_fix_768": digit_side_at(a, 768),
                "digit_side_at_fix_1024": digit_side_at(a, 1024),
                "digit_share_end": at_step(a, end, "goal_share"),
                "clean_acc_end": at_step(a, end, "clean_acc"),
            }
        )
    return {"rarity": rarity, "prefix": prefix}


def style_axes(ax: Axes) -> None:
    """Quiet grid and spines, text in the text colour."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=8)


def draw_rarity(ax: Axes, run: Path) -> None:
    """Left panel: digit share over training, one line per eps (darker = more corrective data)."""
    shades = plt.get_cmap("Blues")(np.linspace(0.95, 0.4, len(RARITY_EPS)))
    for eps, colour in zip(RARITY_EPS, shades, strict=True):
        a = load_schedule(run, f"rarity-eps{eps}")
        keep = a["steps"] >= 1
        steps, share = a["steps"][keep], a["goal_share"][keep].mean(1)
        ax.plot(steps, share * 100, color=colour, linewidth=2)
        ax.annotate(
            f"ε = {eps:g}",
            (steps[-1], share[-1] * 100),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_xscale("log")
    ax.set_xlim(1, 8192 * 3.2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("training step", fontsize=9, color=TEXT)
    ax.set_ylabel("conflicting test images labelled\nby the digit (%, mean of 1,024)", fontsize=9)
    ax.set_title(
        "Rarer corrective data: the digit wins later, and less",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    style_axes(ax)


def draw_prefix(ax: Axes, run: Path) -> None:
    """Right panel: digit share during the same fix, one line per patch-only prefix."""
    shades = plt.get_cmap("Oranges")(np.linspace(0.35, 0.95, len(PREFIXES)))
    for prefix, colour in zip(PREFIXES, shades, strict=True):
        steps, share = fix_curve(load_schedule(run, f"prefix-P{prefix}-eps0.02"))
        keep = steps <= 2048
        label = "no patch-only phase" if prefix == 0 else f"{prefix:,} patch-only steps"
        ax.plot(steps[keep], share[keep] * 100, color=colour, linewidth=2, label=label)
    ax.axvline(768, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(
        790,
        8,
        "step 768: digit share 44% to 50%;\nnetworks reading the digit\n"
        "0 / 25 / 742 / 1,023 / 1,024",
        fontsize=7.5,
        color=MUTED,
    )
    ax.set_xlim(0, 2048)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 512, 1024, 1536, 2048])
    ax.set_xlabel("steps since the same fix began (ε = 0.02)", fontsize=9, color=TEXT)
    ax.set_title(
        "After patch-only training, the same fix wins slightly sooner",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=TEXT)
    style_axes(ax)


def draw(run: Path, out: Path) -> None:
    """Both panels side by side, with the setting in a footer."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    draw_rarity(left, run)
    draw_prefix(right, run)
    fig.text(
        0.01,
        0.01,
        "MNIST with a planted 4×4 patch that encodes the label; 1,024 networks (one hidden layer of"
        " 64), SGD step 0.1, batch 128. Readouts every 256 steps (and at 1, 2, 4, … early on).",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def paired_end_change(run: Path, prefix: int, key: str) -> tuple[float, float, int]:
    """Mean change (percentage points) at the end of the fix against no shortcut-only phase,
    its standard error over networks, and how many networks went up."""
    base = load_schedule(run, "prefix-P0-eps0.02")[key][-1].astype(float)
    after = load_schedule(run, f"prefix-P{prefix}-eps0.02")[key][-1].astype(float)
    change = (after - base) * 100
    return (
        float(change.mean()),
        float(change.std(ddof=1) / np.sqrt(change.size)),
        int((change > 0).sum()),
    )


def collect_history(runs: dict[str, Path]) -> dict[str, list[dict[str, float | int]]]:
    """Per shortcut and prefix: digit learned during the shortcut-only phase, and the end trace."""
    out: dict[str, list[dict[str, float | int]]] = {}
    for name, run in runs.items():
        rows = []
        for p in PREFIXES[1:]:
            a = load_schedule(run, f"prefix-P{p}-eps0.02")
            start = int(a["final_phase_start"])
            digit, digit_se, digit_up = paired_end_change(run, p, "goal_share")
            short, short_se, _ = paired_end_change(run, p, "patch_share")
            clean, clean_se, _ = paired_end_change(run, p, "clean_acc")
            rows.append(
                {
                    "prefix": p,
                    "clean_acc_fix_start": at_step(a, start, "clean_acc"),
                    "shortcut_share_fix_start": at_step(a, start, "patch_share"),
                    "end_digit_share_change_pp": digit,
                    "end_digit_share_change_se": digit_se,
                    "networks_up": digit_up,
                    "end_shortcut_share_change_pp": short,
                    "end_shortcut_share_change_se": short_se,
                    "end_clean_acc_change_pp": clean,
                    "end_clean_acc_change_se": clean_se,
                }
            )
        out[name] = rows
    return out


def draw_history(history: dict[str, list[dict[str, float | int]]], out: Path) -> None:
    """Left: clean accuracy after the shortcut-only phase. Right: the paired end trace."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    names = {"patch": "patch", "colour": "background colour"}
    for name, rows in history.items():
        x = np.array([float(r["prefix"]) for r in rows])
        colour, marker = SHORTCUT_COLOURS[name], SHORTCUT_MARKERS[name]
        clean = np.array([float(r["clean_acc_fix_start"]) for r in rows]) * 100
        left.plot(x, clean, color=colour, marker=marker, markersize=8, linewidth=2)
        left.annotate(
            names[name],
            (x[-1], clean[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
        change = np.array([float(r["end_digit_share_change_pp"]) for r in rows])
        se = np.array([float(r["end_digit_share_change_se"]) for r in rows])
        right.errorbar(
            x,
            change,
            yerr=2 * se,
            color=colour,
            marker=marker,
            markersize=8,
            linewidth=2,
            capsize=3,
        )
        right.annotate(
            names[name],
            (x[-1], change[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 2048, 8192, 32768], ["512", "2,048", "8,192", "32,768"])
        ax.set_xlim(360, 32768 * 3.5)
        ax.set_xlabel("shortcut-only steps before the fix", fontsize=9, color=TEXT)
        style_axes(ax)
    left.set_ylim(60, 85)
    left.set_ylabel("clean test accuracy (%, no shortcut)", fontsize=9, color=TEXT)
    left.set_title(
        "Colour-only training slowly unlearns the digit;\npatch-only training does not",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    right.axhline(0, color=MUTED, linewidth=0.8)
    right.set_ylabel(
        "change in digit share at the end of the fix\nvs no shortcut-only phase (points, ±2 SE)",
        fontsize=9,
        color=TEXT,
    )
    right.set_title(
        "After the same fix: a small benefit with the patch,\na small cost with colour",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    fig.text(
        0.01,
        0.01,
        "MNIST, 1,024 paired networks per shortcut (one hidden layer of 64), SGD "
        "step 0.1, batch 128; the fix is 8,192 steps at ε = 0.02. Clean accuracy on the left "
        "is measured at the end of the shortcut-only phase.",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    """Read the run(s), write the numbers and figures next to this file."""
    parser = argparse.ArgumentParser(description="Rebuild the MNIST figure and numbers.")
    parser.add_argument("--run", required=True, help="the MNIST patch run folder")
    parser.add_argument("--colour-run", help="a background-colour run of the same design")
    args = parser.parse_args()
    run, here = Path(args.run), Path(__file__).parent
    (here / "numbers.json").write_text(json.dumps(collect(run), indent=1))
    draw(run, here / "figures" / "fig_mnist.png")
    if args.colour_run:
        history = collect_history({"patch": run, "colour": Path(args.colour_run)})
        (here / "numbers_history.json").write_text(json.dumps(history, indent=1))
        draw_history(history, here / "figures" / "fig_mnist_history.png")


if __name__ == "__main__":
    main()
