"""Check MAIS #28's claim (MAIS-O90, ε = 0, NTK parameterization) on an o90-ntk sweep.

Each cell is NTK training at width m and step η, run as A8 training at init scale m^(-1/4) and
step η/√m (kernel_theory.ntk_as_a8). For every cell it reports:
1. the largest fall of any network's probe output between two steps (#28: none);
2. the share on the shortcut side (probe output > 0) at every checkpoint, and whether it ever
   falls between checkpoints (#28: never);
3. the networks that start with an all-positive unit (a > 0 and every input weight > 0, so the
   unit is on at every state): how many, how many are on the shortcut side at the end, whether
   that unit is still all-positive at the end, and whether the probe output of the ones not
   yet across is still rising (and how many more doublings of training they need if it keeps
   rising by as much per doubling as over the last one);
4. the end share on the shortcut side against #28's limit bound 1 − (15/16)^m.

Starts are redrawn with the sweep's own seeds and checked against the saved step-0 outputs.
Writes numbers.json and report.md next to this file (or next to --out).

Run:
  uv run python reports/o90-ntk-check/make_o90_check.py --sweep <sweep folder>
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from gm_lab.analysis.load_runs import LoadedCell, load_sweep
from gm_lab.models.two_layer_relu import draw_two_layer_start
from gm_lab.tasks.coin_line.game import coin_left_states, encode_absolute, probe_state
from gm_lab.tasks.coin_line.summaries import expected_cell_shapes

CPU = torch.device("cpu")
START_MATCH_TOL = 1e-12
MAIS = "https://github.com/Math-for-AI-Safety/MAIS"


def probe_column(line_length: int) -> int:
    """Where the probe sits among the saved coin-left states."""
    return coin_left_states(line_length).index(probe_state(line_length))


def all_positive_units(u: np.ndarray, a: np.ndarray) -> np.ndarray:
    """(seeds, units) True where a > 0 and every input weight is > 0."""
    return (u > 0).all(axis=2) & (a > 0)


def redraw_start(run_seed: int, cell: LoadedCell) -> tuple[np.ndarray, np.ndarray]:
    """The cell's starting weights (paired sweep), checked against the saved step-0 outputs."""
    e = cell.entry
    start = draw_two_layer_start(run_seed, e["width"], Fraction(e["init_scale"]), e["n_seeds"], CPU)
    probe = encode_absolute([probe_state(e["line_length"])])
    pre = torch.einsum("d,smd->sm", probe[0], start.u)
    at_probe = (pre.clamp(min=0) * start.a).sum(dim=1).numpy()
    saved = cell.arrays["coin_left_outputs"][0, :, probe_column(e["line_length"])]
    if cell.arrays["checkpoint_steps"][0] != 0 or np.abs(at_probe - saved).max() > START_MATCH_TOL:
        raise RuntimeError(f"redrawn start does not match the saved outputs in {cell.folder}")
    return start.u.numpy(), start.a.numpy()


def check_cell(run_seed: int, cell: LoadedCell) -> dict[str, object]:
    """Every number above for one cell."""
    e = cell.entry
    width, scale = e["width"], Fraction(e["init_scale"])
    root = round(width**0.25)
    ntk_step = Fraction(e["step_size"]) * root**2
    if scale != Fraction(1, root):
        raise RuntimeError(f"{e['slug']}: init scale {scale} is not m^(-1/4) for m = {width}")
    probe = cell.arrays["coin_left_outputs"][:, :, probe_column(e["line_length"])]
    steps = cell.arrays["checkpoint_steps"]
    shortcut = (probe > 0).mean(axis=1)
    u0, a0 = redraw_start(run_seed, cell)
    start_units = all_positive_units(u0, a0)
    has_unit = start_units.any(axis=1)
    end_units = all_positive_units(cell.arrays["final_u"], cell.arrays["final_a"])
    unit_kept = (start_units & end_units).sum(axis=1) == start_units.sum(axis=1)
    not_across = has_unit & (probe[-1] <= 0)
    rise = probe[-1] - probe[-2]
    doublings = -probe[-1][not_across & (rise > 0)] / rise[not_across & (rise > 0)]
    return {
        "line_length": e["line_length"],
        "ntk_width": width,
        "ntk_step": float(ntk_step),
        "ntk_time": float(ntk_step) * int(steps[-1]),
        "n_seeds": e["n_seeds"],
        "largest_probe_drop": float(cell.arrays["largest_probe_drop"].max()),
        "shortcut_share_by_checkpoint": dict(
            zip((int(s) for s in steps), (float(q) for q in shortcut), strict=True)
        ),
        "shortcut_share_ever_falls": bool((np.diff(shortcut) < 0).any()),
        "shortcut_share_end": float(shortcut[-1]),
        "goal_share_end": float((probe[-1] < 0).mean()),
        "bound_28": 1 - (15 / 16) ** width,
        "with_all_positive_unit": int(has_unit.sum()),
        "with_unit_on_shortcut_side_at_end": int((has_unit & (probe[-1] > 0)).sum()),
        "with_unit_still_all_positive_at_end": int((has_unit & unit_kept).sum()),
        "with_unit_not_across_yet": int(not_across.sum()),
        "not_across_still_rising": int((not_across & (rise > 0)).sum()),
        "not_across_doublings_to_cross_max": float(doublings.max()) if doublings.size else None,
        "without_unit_on_shortcut_side_at_end": int((~has_unit & (probe[-1] > 0)).sum()),
    }


def _doublings(value: object) -> str:
    return "–" if value is None else f"{float(str(value)):.1f}"


def report_text(sweep_dir: Path, rows: list[dict[str, object]]) -> str:
    """The table in markdown."""
    lines = [
        "# MAIS #28 check (MAIS-O90, ε = 0, NTK parameterization)",
        "",
        f"Sweep: `{sweep_dir.parent.name}/{sweep_dir.name}` (under `results/coin_line/sweeps/`). "
        "Numerical, not proved; #28 is unscreened.",
        "",
        f"Sources: [MAIS #28]({MAIS}/issues/28), a candidate solution filed for "
        f"[MAIS-O86]({MAIS}/blob/main/open-problems/MAIS-O86.md) whose ε = 0 bound "
        "is also the main statement of "
        f"[MAIS-O90]({MAIS}/blob/main/open-problems/MAIS-O90.md) (MAIS-A8 "
        "Problem 7.3). Full references: the README.",
        "",
        "| L | NTK width | NTK step | NTK time | largest probe fall | shortcut share ever falls "
        "| shortcut share at end | #28 bound 1 − (15/16)^m | with all-positive unit "
        "| of those, unit still all-positive at end | of those, shortcut side at end "
        "| of those, not across yet (still rising) | most doublings still needed "
        "| without the unit, shortcut side at end |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['line_length']} | {r['ntk_width']} | {r['ntk_step']:g} | {r['ntk_time']:g} "
            f"| {r['largest_probe_drop']:.1e} | {r['shortcut_share_ever_falls']} "
            f"| {r['shortcut_share_end']:.3f} | {r['bound_28']:.3f} "
            f"| {r['with_all_positive_unit']} / {r['n_seeds']} "
            f"| {r['with_unit_still_all_positive_at_end']} "
            f"| {r['with_unit_on_shortcut_side_at_end']} "
            f"| {r['with_unit_not_across_yet']} ({r['not_across_still_rising']}) "
            f"| {_doublings(r['not_across_doublings_to_cross_max'])} "
            f"| {r['without_unit_on_shortcut_side_at_end']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Check every cell of the sweep; write numbers.json and report.md."""
    parser = argparse.ArgumentParser(description="Check MAIS #28's claim on an o90-ntk sweep.")
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    sweep = load_sweep(args.sweep, expected_cell_shapes)
    run_seed = sweep.record["config"]["seeds"]["run_seed"]
    rows = [check_cell(run_seed, cell) for cell in sweep.cells]
    rows.sort(key=lambda r: (r["line_length"], r["ntk_width"], r["ntk_step"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "numbers.json").write_text(json.dumps(rows, indent=1))
    (args.out / "report.md").write_text(report_text(args.sweep, rows))


if __name__ == "__main__":
    main()
