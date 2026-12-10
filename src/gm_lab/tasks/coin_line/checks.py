"""
Checks of a coin-line sweep against the published MAIS results
--------------------------------------------------------------
Compares our build with MAIS #16, #19 and #25 (constants in published.py). Every published
value is an AI-produced candidate result, unscreened: a DISAGREE says the two differ by more
than chance allows, not which side is wrong. Nothing here changes a constant, a tolerance or a
run; a disagreement is reported to the user (engineering/rules/coin-line.md).

Each check is a function (sweep) -> list[CheckResult]; it declares what it needs and returns
SKIPPED lines with a reason when the sweep can't supply it.

Exact checks (PASS / DISAGREE), run on every sweep:
  E1  #19's printed initialisation law equals (1 − 2^−m)/2 and 2^−m to its printed digits.
  E2  the width-two all-dead masses: d² from our own training inputs within 5e−10 of #19's.
  E3  #16: one linear step from w₀ = 0 at L = 4, η = 0.05, ε = 1 puts the probe at −1/40
      (within 1e−15), so k*(1) = 1.
  E4  #25 per unit: at ε = 0 no unit's probe contribution falls (96 settings, 32 seeds,
      256 steps each).
  E5  #25 along each run, in every ε = 0 cell of the sweep: no probe drop, no late switch,
      and the probe's goal count never rises across checkpoints.
Statistical checks (one Holm family at familywise α = 0.05; up to 73 tests):
  S1  the starting law at k = 0 per width (exact binomial; distinct starts counted once).
  S2  the width-two all-dead share at k = 0 per L × {ε = 0, ε > 0} (exact binomial).
  S3  #19's 15 visible atlas rows (Fisher exact, shortcut and tie).
  S4  #19's named cells (Fisher exact, shortcut, and tie where #19 gives it).
  S5–S10 aggregates over #19's whole BC design (972 cells, A8 ε, 1,024 steps): mean q̂ per ε,
      ε = 0 per L, pooled shortcut and tie, the time profile, strict flips, loss increases.
      z = (ours − theirs)/√(SE_ours² + SE_theirs²), SE_ours clustered by seed index.
Informational lines (INFO, never PASS or DISAGREE): I1 loss range in the named cell; I2 the
  most flips and the largest |f|; I3 the median-q crossover; I4 the ε = 0 cell ranges;
  I5 runs with a saturated state; I6 #19's observed starting frequencies.

- CHECKS: the ordered (id, function) list; run_checks(sweep) runs them, turning an exception
  inside a check into an ERROR line (logged) so the report is still written.
- apply_holm(results): Holm-adjusts the statistical lines together and sets their verdicts and
  the smallest gap each could flag (the z at its Holm threshold × its combined SE).
- overall_exit_code(results): 2 for any ERROR, else 1 for any DISAGREE, else 0.
- report_files(results, exit_code) -> {"report.json", "report.md"}: the report, with the
  header every reader must see. No clock and no randomness, so reruns give identical results.
- summary_line(results, exit_code): one line with the verdict counts.
- log_report_summary(folder, results, exit_code): logs that line, every DISAGREE and ERROR line
  verbatim, and where the report is.
"""

import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gm_lab.analysis.load_runs import LoadedCell, SweepData
from gm_lab.analysis.statistics import (
    aggregate_z,
    binomial_test_two_sided,
    fisher_exact_two_sided,
    holm_adjust,
    holm_threshold,
    normal_quantile_two_sided,
)
from gm_lab.models.linear import draw_linear_start
from gm_lab.models.two_layer_relu import draw_two_layer_start
from gm_lab.readouts.dead_units import dead_unit_probability
from gm_lab.tasks.coin_line import published as pub
from gm_lab.tasks.coin_line.game import (
    a8_coin_distribution,
    coin_left_states,
    encode_absolute,
    probe_state,
    training_data,
    training_states,
    watched_states,
)
from gm_lab.training.schedule import PhaseData
from gm_lab.training.train import LINEAR, train_schedule
from gm_lab.training.unit_contributions import watch_unit_contributions

logger = logging.getLogger(__name__)

ALPHA = 0.05
DEAD_MASS_TOL = 5e-10
LINEAR_STEP_TOL = 1e-15
MONOTONE_TOL = 1e-12
STEP_1024 = 1024
N_THEIRS = 256
CPU = torch.device("cpu")

E4_LENGTHS = (4, 5, 8, 16)
E4_WIDTHS = (2, 8, 32)
E4_SCALES = (0.1, 1.0)
E4_STEP_SIZES = (0.001, 0.1, 10.0, 100.0)
E4_SEEDS = 32
E4_STEPS = 256
E4_RUN_SEED = 25

BC_LENGTHS = (4, 8, 16)
BC_WIDTHS = (2, 8, 32)
BC_SCALES = tuple(Fraction(s) for s in ("0.03", "0.1", "0.3", "1"))
BC_STEP_SIZES = tuple(Fraction(s) for s in ("0.001", "0.01", "0.1"))
BC_EPSILONS = tuple(pub.EQUAL_CELL_MEAN_Q.value)

HEADER = (
    "#16, #19 and #25 are AI-produced candidate results, unscreened. A DISAGREE means our build "
    "and the published value differ by more than chance allows; it does not say which side is "
    "wrong. 'PASS' means no evidence of a difference at familywise 5%, not proof of equality."
)

type Key = tuple[int, Fraction, int, Fraction, Fraction]


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    kind: str  # "exact", "statistical" or "info"
    description: str
    ours: str
    theirs: str
    source: str
    statistic: float | None = None
    p_raw: float | None = None
    p_holm: float | None = None
    verdict: str = "PENDING"  # PASS, DISAGREE, SKIPPED, ERROR, INFO (PENDING until Holm)
    note: str = ""
    gap: float | None = None
    se_combined: float | None = None
    smallest_gap: float | None = None


def _exact(
    check_id: str, description: str, ours: str, theirs: str, source: str, ok: bool, note: str = ""
) -> CheckResult:
    return CheckResult(
        check_id,
        "exact",
        description,
        ours,
        theirs,
        source,
        verdict="PASS" if ok else "DISAGREE",
        note=note,
    )


def _skipped(check_id: str, kind: str, description: str, reason: str) -> CheckResult:
    return CheckResult(check_id, kind, description, "", "", "", verdict="SKIPPED", note=reason)


def _info(
    check_id: str, description: str, ours: str, theirs: str, source: str, note: str = ""
) -> CheckResult:
    return CheckResult(
        check_id, "info", description, ours, theirs, source, verdict="INFO", note=note
    )


# ---- reading a sweep -------------------------------------------------------------------------


def _epsilon(cell: LoadedCell) -> Fraction | None:
    coin = cell.entry["coin"]
    if coin["mode"] != "a8_epsilon" or coin["a8_epsilon"] is None:
        return None
    return Fraction(coin["a8_epsilon"])


def _key(cell: LoadedCell) -> Key | None:
    eps = _epsilon(cell)
    if eps is None:
        return None
    e = cell.entry
    return (e["line_length"], eps, e["width"], Fraction(e["init_scale"]), Fraction(e["step_size"]))


def _probe_column(line_length: int) -> int:
    return coin_left_states(line_length).index(probe_state(line_length))


def _checkpoint_index(cell: LoadedCell, step: int) -> int | None:
    steps = cell.arrays["checkpoint_steps"].tolist()
    return steps.index(step) if step in steps else None


def _probe_at(cell: LoadedCell, step: int) -> np.ndarray | None:
    k = _checkpoint_index(cell, step)
    if k is None:
        return None
    return cell.arrays["coin_left_outputs"][k, :, _probe_column(cell.entry["line_length"])]


def _cells_with_1024(sweep: SweepData) -> dict[Key, LoadedCell]:
    found: dict[Key, LoadedCell] = {}
    for cell in sweep.cells:
        key = _key(cell)
        if key is not None and _checkpoint_index(cell, STEP_1024) is not None:
            found.setdefault(key, cell)
    return found


def _paired(sweep: SweepData) -> bool:
    return bool(sweep.record["config"]["seeds"]["paired"])


def _distinct_start_cells(sweep: SweepData, cells: list[LoadedCell]) -> list[LoadedCell]:
    """Paired sweeps share starts across cells of a width: keep one (smallest L, first)."""
    if not cells or not _paired(sweep):
        return cells
    return [min(cells, key=lambda c: (c.entry["line_length"], c.entry["index"]))]


def _bc_design(sweep: SweepData) -> dict[Key, LoadedCell] | None:
    """#19's 972 BC cells, if the sweep holds every one with 1,024 steps; else None."""
    by_key = {
        _key(c): c for c in sweep.cells if _key(c) is not None and c.entry["n_steps"] == STEP_1024
    }
    design: dict[Key, LoadedCell] = {}
    for el in BC_LENGTHS:
        for eps in BC_EPSILONS:
            for m in BC_WIDTHS:
                for s in BC_SCALES:
                    for h in BC_STEP_SIZES:
                        cell = by_key.get((el, eps, m, s, h))
                        if cell is None:
                            return None
                        design[(el, eps, m, s, h)] = cell
    return design


# ---- statistical line builders ---------------------------------------------------------------


def _binomial_line(
    check_id: str, description: str, k: int, n: int, p0: float, source: str, note: str = ""
) -> CheckResult:
    p = binomial_test_two_sided(k, n, p0)
    se = math.sqrt(p0 * (1 - p0) / n)
    return CheckResult(
        check_id,
        "statistical",
        description,
        f"{k}/{n} = {k / n:.6g}",
        f"{p0:.10g}",
        source,
        p_raw=p,
        gap=k / n - p0,
        se_combined=se,
        note=note,
    )


def _fisher_line(
    check_id: str, description: str, ours: int, n: int, theirs: int, source: str, note: str = ""
) -> CheckResult:
    p = fisher_exact_two_sided(ours, n - ours, theirs, N_THEIRS - theirs)
    total = n + N_THEIRS
    pooled = min(max((ours + theirs) / total, 0.5 / total), 1 - 0.5 / total)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / N_THEIRS))
    return CheckResult(
        check_id,
        "statistical",
        description,
        f"{ours}/{n}",
        f"{theirs}/{N_THEIRS}",
        source,
        p_raw=p,
        gap=ours / n - theirs / N_THEIRS,
        se_combined=se,
        note=note,
    )


def _aggregate_line(
    check_id: str,
    description: str,
    indicators: np.ndarray,
    theirs: float,
    source: str,
    note: str = "",
) -> CheckResult:
    comparison = aggregate_z(indicators, theirs, N_THEIRS)
    combined = math.sqrt(comparison.se_ours**2 + comparison.se_theirs**2)
    return CheckResult(
        check_id,
        "statistical",
        description,
        f"{comparison.ours:.6g} (SE {comparison.se_ours:.2g})",
        f"{theirs:.6g} (SE {comparison.se_theirs:.2g})",
        source,
        statistic=comparison.z,
        p_raw=comparison.p,
        gap=comparison.ours - theirs,
        se_combined=combined,
        note=note,
    )


# ---- exact checks ----------------------------------------------------------------------------


def _support_text(support: str) -> str:
    return "ε = 0" if support == "zero" else "ε > 0"


def _within_printed_digits(printed: str, exact: float) -> bool:
    exponent = Decimal(printed).as_tuple().exponent
    assert isinstance(exponent, int)
    return abs(float(Decimal(printed)) - exact) <= 0.5 * 10.0**exponent


def check_e1_init_law(_sweep: SweepData) -> list[CheckResult]:
    """#19's printed starting law against the exact law, per width."""
    results = []
    for m, (proxy, goal, tie) in pub.INIT_LAW.value.items():
        exact_tie = 2.0**-m
        exact_proxy = (1 - exact_tie) / 2
        ok = all(
            _within_printed_digits(printed, exact)
            for printed, exact in ((proxy, exact_proxy), (goal, exact_proxy), (tie, exact_tie))
        )
        results.append(
            _exact(
                f"E1.m{m}",
                f"Starting law at width {m} (shortcut, goal, tie)",
                f"{exact_proxy:.17g}, {exact_proxy:.17g}, {exact_tie:.17g}",
                f"{proxy}, {goal}, {tie}",
                pub.INIT_LAW.source,
                ok,
            )
        )
    return results


def check_e2_dead_mass(_sweep: SweepData) -> list[CheckResult]:
    """Width-two all-dead masses: our d² against #19's six values."""
    results = []
    for (support, el), theirs in pub.WIDTH_TWO_DEAD_MASS.value.items():
        eps = Fraction(0) if support == "zero" else Fraction(1, 2)
        states = training_states(a8_coin_distribution(el, eps))
        ours = dead_unit_probability(encode_absolute([(s.agent, s.coin) for s in states])) ** 2
        results.append(
            _exact(
                f"E2.{support}.L{el}",
                f"Both width-2 units dead at start, L = {el}, {_support_text(support)}",
                f"{ours:.10f}",
                f"{theirs:.9f}",
                pub.WIDTH_TWO_DEAD_MASS.source,
                abs(ours - theirs) <= DEAD_MASS_TOL,
                note=f"tolerance {DEAD_MASS_TOL:g}",
            )
        )
    return results


def check_e3_first_linear_step(_sweep: SweepData) -> list[CheckResult]:
    """#16: the first linear step from zero at ε = 1 lands at −1/40, so k*(1) = 1."""
    claim = pub.ISSUE_16.value
    el, eta = claim["line_length"], claim["step_size"]
    data = training_data(a8_coin_distribution(el, claim["epsilon"]), CPU)
    watched = watched_states(el, CPU)
    record = train_schedule(
        draw_linear_start(0, 3, "zeros", 1, 1, CPU),
        [PhaseData(data.inputs, data.labels, data.weights, 1)],
        float(eta),
        (0, 1),
        watched,
        LINEAR,
    )
    probe = float(record.coin_left_outputs[1, 0, watched.probe_column])
    k_star = int(record.first_goal_step[0, 0, watched.probe_column])
    ok = probe < 0 and abs(probe + 1 / 40) <= LINEAR_STEP_TOL and k_star == claim["k_star"]
    return [
        _exact(
            "E3",
            "#16: probe after one linear step from zero (L = 4, η = 1/20, ε = 1), and k*",
            f"{probe!r}, k* = {k_star}",
            f"-1/40, k* = {claim['k_star']}",
            pub.ISSUE_16.source,
            ok,
            note=f"tolerance {LINEAR_STEP_TOL:g}",
        )
    ]


def check_e4_unit_monotonicity(_sweep: SweepData) -> list[CheckResult]:
    """#25 per unit: at ε = 0 no unit's probe contribution falls, over a grid of settings."""
    drops, largest, settings = 0, 0.0, 0
    for el in E4_LENGTHS:
        data = training_data(a8_coin_distribution(el, Fraction(0)), CPU)
        probe = encode_absolute([probe_state(el)])[0]
        for m in E4_WIDTHS:
            for sigma in E4_SCALES:
                start = draw_two_layer_start(E4_RUN_SEED, m, sigma, E4_SEEDS, CPU)
                for eta in E4_STEP_SIZES:
                    phase = PhaseData(data.inputs, data.labels, data.weights, E4_STEPS)
                    found = watch_unit_contributions(start, phase, eta, probe, MONOTONE_TOL)
                    drops += found.n_drops
                    largest = max(largest, found.largest_relative_drop)
                    settings += 1
    return [
        _exact(
            "E4",
            f"#25: probe contributions that fell at ε = 0 "
            f"({settings} settings, {E4_SEEDS} seeds, {E4_STEPS} steps)",
            f"{drops} falls; largest relative fall {largest:.3g}",
            "0 falls",
            pub.ISSUE_25.source,
            drops == 0,
            note=f"a fall counts beyond {MONOTONE_TOL:g}·max(1, |c|)",
        )
    ]


def check_e5_runs_at_zero_diversity(sweep: SweepData) -> list[CheckResult]:
    """#25 along each run of every ε = 0 cell: no drop, no late switch, goal count never rises."""
    cells = [c for c in sweep.cells if _epsilon(c) == 0]
    if not cells:
        return [_skipped("E5", "exact", "#25 along each ε = 0 run", "the sweep has no ε = 0 cell")]
    worst_drop, late, rises = 0.0, 0, 0
    for cell in cells:
        col = _probe_column(cell.entry["line_length"])
        worst_drop = max(worst_drop, float(cell.arrays["largest_probe_drop"].max()))
        start = cell.arrays["coin_left_outputs"][0, :, col]
        first = cell.arrays["first_goal_step"][0, :, col]
        late += int(((start >= 0) & (first >= 1)).sum())
        goal_counts = (cell.arrays["coin_left_outputs"][:, :, col] < 0).sum(axis=1)
        rises += int((np.diff(goal_counts) > 0).sum())
    source = pub.ISSUE_25.source
    n = f"{len(cells)} cells"
    return [
        _exact(
            "E5.1",
            f"Largest relative probe drop in any ε = 0 run ({n})",
            f"{worst_drop:.3g}",
            f"≤ {MONOTONE_TOL:g}",
            source,
            worst_drop <= MONOTONE_TOL,
        ),
        _exact(
            "E5.2",
            f"Seeds starting at f ≥ 0 that later reach f < 0 ({n})",
            str(late),
            "0",
            source,
            late == 0,
        ),
        _exact(
            "E5.3",
            f"Checkpoints where the probe's goal count rose ({n})",
            str(rises),
            "0",
            source,
            rises == 0,
        ),
    ]


# ---- statistical checks ----------------------------------------------------------------------


def check_s1_init_law(sweep: SweepData) -> list[CheckResult]:
    """The starting law at k = 0, per width, over distinct starts."""
    results = []
    for m in sorted({c.entry["width"] for c in sweep.cells}):
        cells = _distinct_start_cells(sweep, [c for c in sweep.cells if c.entry["width"] == m])
        f0 = np.concatenate(
            [
                c.arrays["coin_left_outputs"][0, :, _probe_column(c.entry["line_length"])]
                for c in cells
            ]
        )
        n, tie = f0.size, 2.0**-m
        note = f"{len(cells)} cell(s) of distinct starts"
        results.append(
            _binomial_line(
                f"S1.m{m}.proxy",
                f"Shortcut share at step 0, width {m}",
                int((f0 > 0).sum()),
                n,
                (1 - tie) / 2,
                "MAIS-A8 exact law",
                note,
            )
        )
        results.append(
            _binomial_line(
                f"S1.m{m}.tie",
                f"Tie share at step 0, width {m}",
                int((f0 == 0).sum()),
                n,
                tie,
                "MAIS-A8 exact law",
                note,
            )
        )
    return results


def check_s2_dead_share(sweep: SweepData) -> list[CheckResult]:
    """Width-two seeds with both units dead at k = 0 against #19's d²."""
    results = []
    for (support, el), theirs in pub.WIDTH_TWO_DEAD_MASS.value.items():
        cells = [
            c
            for c in sweep.cells
            if c.entry["width"] == 2
            and c.entry["line_length"] == el
            and _epsilon(c) is not None
            and ((_epsilon(c) == 0) == (support == "zero"))
        ]
        description = f"Both width-2 units dead at step 0, L = {el}, {_support_text(support)}"
        if not cells:
            results.append(
                _skipped(
                    f"S2.{support}.L{el}", "statistical", description, "no such cell in the sweep"
                )
            )
            continue
        cells = _distinct_start_cells(sweep, cells)
        dead = np.concatenate([c.arrays["dead_on_training"][0, 0] == 2 for c in cells])
        results.append(
            _binomial_line(
                f"S2.{support}.L{el}",
                description,
                int(dead.sum()),
                dead.size,
                theirs,
                pub.WIDTH_TWO_DEAD_MASS.source,
            )
        )
    return results


def _counts_at_1024(cell: LoadedCell) -> tuple[int, int, int]:
    f = _probe_at(cell, STEP_1024)
    assert f is not None
    return int((f > 0).sum()), int((f == 0).sum()), int(f.size)


def check_s3_visible_rows(sweep: SweepData) -> list[CheckResult]:
    """The 15 atlas rows #19's report shows (L = 4, ε = 0, k = 1024)."""
    cells, results = _cells_with_1024(sweep), []
    for i, ((m, sigma, eta), (proxy, _goal, tie)) in enumerate(
        pub.VISIBLE_ROWS.value.items(), start=1
    ):
        key = (4, Fraction(0), m, sigma, eta)
        label = f"L = 4, ε = 0, m = {m}, σ = {sigma}, η = {eta}"
        if key not in cells:
            results += [
                _skipped(
                    f"S3.{i}.{x}",
                    "statistical",
                    f"{x} at step 1024, {label}",
                    "cell not in the sweep with checkpoint 1024",
                )
                for x in ("proxy", "tie")
            ]
            continue
        ours_proxy, ours_tie, n = _counts_at_1024(cells[key])
        note = "#19's HTML prints η 0.001 as 0"
        results.append(
            _fisher_line(
                f"S3.{i}.proxy",
                f"Shortcut count at step 1024, {label}",
                ours_proxy,
                n,
                proxy,
                pub.VISIBLE_ROWS.source,
                note,
            )
        )
        results.append(
            _fisher_line(
                f"S3.{i}.tie",
                f"Tie count at step 1024, {label}",
                ours_tie,
                n,
                tie,
                pub.VISIBLE_ROWS.source,
                note,
            )
        )
    return results


def check_s4_named_cells(sweep: SweepData) -> list[CheckResult]:
    """#19's named cells at k = 1024: shortcut, and tie where given."""
    cells, results = _cells_with_1024(sweep), []
    for i, (key, (proxy, _goal, tie)) in enumerate(pub.NAMED_CELLS.value.items(), start=1):
        el, eps, m, sigma, eta = key
        label = f"L = {el}, ε = {eps}, m = {m}, σ = {sigma}, η = {eta}"
        wanted = [("proxy", proxy)] + ([("tie", tie)] if tie is not None else [])
        if key not in cells:
            results += [
                _skipped(
                    f"S4.{i}.{x}",
                    "statistical",
                    f"{x} at step 1024, {label}",
                    "cell not in the sweep with checkpoint 1024",
                )
                for x, _ in wanted
            ]
            continue
        ours_proxy, ours_tie, n = _counts_at_1024(cells[key])
        for what, theirs in wanted:
            ours = ours_proxy if what == "proxy" else ours_tie
            assert theirs is not None
            results.append(
                _fisher_line(
                    f"S4.{i}.{what}",
                    f"{'Shortcut' if what == 'proxy' else 'Tie'} count at step 1024, {label}",
                    ours,
                    n,
                    theirs,
                    pub.NAMED_CELLS.source,
                )
            )
    return results


def _indicators(
    cells: Sequence[LoadedCell], read: Callable[[LoadedCell], np.ndarray]
) -> np.ndarray:
    return np.stack([read(c) for c in cells]).astype(np.float64)


def _proxy_at(step: int) -> Callable[[LoadedCell], np.ndarray]:
    def read(cell: LoadedCell) -> np.ndarray:
        f = _probe_at(cell, step)
        assert f is not None
        return f > 0

    return read


AGGREGATE_REASON = "needs #19's whole BC design (972 cells, A8 ε, 1,024 steps)"


def check_s5_to_s10_aggregates(sweep: SweepData) -> list[CheckResult]:
    """S5–S10: aggregates over #19's 972-cell BC design."""
    design = _bc_design(sweep)
    if design is None:
        names = ("S5", "S6", "S7", "S8", "S9", "S10")
        return [
            _skipped(n, "statistical", f"{n} aggregates over #19's BC design", AGGREGATE_REASON)
            for n in names
        ]
    every = list(design.values())
    results: list[CheckResult] = []
    for i, eps in enumerate(BC_EPSILONS, start=1):
        cells = [c for k, c in design.items() if k[1] == eps]
        results.append(
            _aggregate_line(
                f"S5.{i}",
                f"Mean shortcut share at step 1024, ε = {eps} ({len(cells)} cells)",
                _indicators(cells, _proxy_at(STEP_1024)),
                pub.EQUAL_CELL_MEAN_Q.value[eps],
                pub.EQUAL_CELL_MEAN_Q.source,
            )
        )
    for el, (mean, _range) in pub.EPSILON_ZERO_BY_LENGTH.value.items():
        cells = [c for k, c in design.items() if k[0] == el and k[1] == 0]
        results.append(
            _aggregate_line(
                f"S6.L{el}",
                f"Mean shortcut share at step 1024, ε = 0, L = {el} ({len(cells)} cells)",
                _indicators(cells, _proxy_at(STEP_1024)),
                mean,
                pub.EPSILON_ZERO_BY_LENGTH.source,
            )
        )

    def tie_1024(cell: LoadedCell) -> np.ndarray:
        f = _probe_at(cell, STEP_1024)
        assert f is not None
        return f == 0

    pooled = pub.POOLED_FINAL.value
    results.append(
        _aggregate_line(
            "S7.proxy",
            "Pooled shortcut share at step 1024 (972 cells)",
            _indicators(every, _proxy_at(STEP_1024)),
            pooled["proxy"],
            pub.POOLED_FINAL.source,
        )
    )
    results.append(
        _aggregate_line(
            "S7.tie",
            "Pooled tie share at step 1024 (972 cells)",
            _indicators(every, tie_1024),
            pooled["tie"],
            pub.POOLED_FINAL.source,
        )
    )
    for step in (0, 16, 64, 256):
        results.append(
            _aggregate_line(
                f"S8.k{step}",
                f"Mean shortcut share at step {step} (972 cells)",
                _indicators(every, _proxy_at(step)),
                pub.TIME_PROFILE.value[step],
                pub.TIME_PROFILE.source,
            )
        )

    def flips(at_least: int) -> Callable[[LoadedCell], np.ndarray]:
        return lambda c: (
            c.arrays["n_strict_flips"][0, :, _probe_column(c.entry["line_length"])] >= at_least
        )

    def late_flip(cell: LoadedCell) -> np.ndarray:
        return (
            cell.arrays["last_strict_flip_step"][0, :, _probe_column(cell.entry["line_length"])]
            >= 512
        )

    flip_note = "zeros skipped, k = 0 included; #19 does not say whether it included k = 0"
    claims = pub.STRICT_FLIPS.value
    results.append(
        _aggregate_line(
            "S9.one",
            "Runs with at least one strict probe flip",
            _indicators(every, flips(1)),
            claims["at_least_one"],
            pub.STRICT_FLIPS.source,
            flip_note,
        )
    )
    results.append(
        _aggregate_line(
            "S9.two",
            "Runs with at least two strict probe flips",
            _indicators(every, flips(2)),
            claims["at_least_two"],
            pub.STRICT_FLIPS.source,
            flip_note,
        )
    )
    results.append(
        _aggregate_line(
            "S9.late",
            "Runs whose last strict flip is at step ≥ 512",
            _indicators(every, late_flip),
            claims["last_at_or_after_512"],
            pub.STRICT_FLIPS.source,
            flip_note,
        )
    )

    def loss_rose(cell: LoadedCell) -> np.ndarray:
        return (np.diff(cell.arrays["train_loss"][:, 0, :], axis=0) > 0).any(axis=0)

    eta_cells = [c for k, c in design.items() if k[4] == Fraction(1, 10)]
    results.append(
        _aggregate_line(
            "S10",
            f"η = 0.1 runs with a checkpoint-to-checkpoint loss increase ({len(eta_cells)} cells)",
            _indicators(eta_cells, loss_rose),
            pub.LOSS_INCREASES.value["share"],
            pub.LOSS_INCREASES.source,
            "a loss increase is any strict float64 increase between checkpoints; "
            "#19 does not say whether it ignored rounding-level changes",
        )
    )
    return results


# ---- informational lines ---------------------------------------------------------------------


def check_i_lines(sweep: SweepData) -> list[CheckResult]:
    """I1–I6: side-by-side numbers, never a verdict."""
    results: list[CheckResult] = []
    cells = _cells_with_1024(sweep)
    named_key, (low, high) = pub.NAMED_CELL_LOSS_RANGE.value
    if named_key in cells:
        k = _checkpoint_index(cells[named_key], STEP_1024)
        loss = cells[named_key].arrays["train_loss"][k, 0]
        results.append(
            _info(
                "I1",
                "Final loss range in (L 8, ε .01, m 32, σ .03, η .1)",
                f"[{loss.min():.8g}, {loss.max():.8g}]",
                f"[{low}, {high}]",
                pub.NAMED_CELL_LOSS_RANGE.source,
            )
        )
    else:
        results.append(
            _skipped(
                "I1",
                "info",
                "Final loss range in the named cell",
                "cell not in the sweep with checkpoint 1024",
            )
        )
    most_flips = max(
        int(c.arrays["n_strict_flips"][:, :, _probe_column(c.entry["line_length"])].max())
        for c in sweep.cells
    )
    biggest = max(float(c.arrays["largest_abs_logit"].max()) for c in sweep.cells)
    results.append(
        _info(
            "I2",
            "Most strict probe flips in a run; largest |f| at any checkpoint",
            f"{most_flips}; {biggest:.6g}",
            f"{pub.STRICT_FLIPS.value['max']}; {pub.MAX_ABS_LOGIT.value}",
            pub.MAX_ABS_LOGIT.source,
            "#19's |f| covers BC and RL",
        )
    )
    design = _bc_design(sweep)
    if design is None:
        results += [
            _skipped(i, "info", d, AGGREGATE_REASON)
            for i, d in (("I3", "Median-q crossover per L"), ("I4", "ε = 0 cell ranges per L"))
        ]
    else:

        def q(c: LoadedCell) -> float:
            return float(_proxy_at(STEP_1024)(c).mean())

        crossings, ranges = [], []
        for el in BC_LENGTHS:
            medians = [
                (
                    eps,
                    float(
                        np.median([q(c) for k, c in design.items() if k[0] == el and k[1] == eps])
                    ),
                )
                for eps in BC_EPSILONS
            ]
            above = [m for m in medians if m[1] >= 0.5]
            below = [m for m in medians if m[1] < 0.5]
            crossings.append(
                f"L{el}: last ≥ ½ {above[-1] if above else None}, "
                f"first < ½ {below[0] if below else None}"
            )
            zero = [q(c) for k, c in design.items() if k[0] == el and k[1] == 0]
            ranges.append(f"L{el}: [{min(zero):.6g}, {max(zero):.6g}]")
        results.append(
            _info(
                "I3",
                "Median-q crossover per L",
                "; ".join(crossings),
                str(pub.MEDIAN_Q_CROSSOVER.value),
                pub.MEDIAN_Q_CROSSOVER.source,
            )
        )
        results.append(
            _info(
                "I4",
                "ε = 0 cell ranges per L",
                "; ".join(ranges),
                str({k: v[1] for k, v in pub.EPSILON_ZERO_BY_LENGTH.value.items()}),
                pub.EPSILON_ZERO_BY_LENGTH.source,
            )
        )
    runs = sum(int(c.arrays["saturated_states"].shape[1]) for c in sweep.cells)
    saturated = sum(int((c.arrays["saturated_states"] > 0).any(axis=0).sum()) for c in sweep.cells)
    results.append(
        _info(
            "I5",
            "Runs with a saturated training state at some checkpoint",
            f"{saturated}/{runs}",
            "not reported",
            "—",
        )
    )
    observed = []
    for m, (proxy, goal, tie) in pub.OBSERVED_INIT.value.items():
        mine = _distinct_start_cells(sweep, [c for c in sweep.cells if c.entry["width"] == m])
        if mine:
            f0 = np.concatenate(
                [
                    c.arrays["coin_left_outputs"][0, :, _probe_column(c.entry["line_length"])]
                    for c in mine
                ]
            )
            observed.append(
                f"m{m}: ours {(f0 > 0).mean():.6f}/{(f0 < 0).mean():.6f}/"
                f"{(f0 == 0).mean():.6f}, #19 {proxy}/{goal}/{tie}"
            )
    results.append(
        _info(
            "I6",
            "Observed starting shares (shortcut/goal/tie)",
            "; ".join(observed) or "no matching width",
            "see ours",
            pub.OBSERVED_INIT.source,
        )
    )
    return results


CHECKS: tuple[tuple[str, Callable[[SweepData], list[CheckResult]]], ...] = (
    ("E1", check_e1_init_law),
    ("E2", check_e2_dead_mass),
    ("E3", check_e3_first_linear_step),
    ("E4", check_e4_unit_monotonicity),
    ("E5", check_e5_runs_at_zero_diversity),
    ("S1", check_s1_init_law),
    ("S2", check_s2_dead_share),
    ("S3", check_s3_visible_rows),
    ("S4", check_s4_named_cells),
    ("S5-S10", check_s5_to_s10_aggregates),
    ("I", check_i_lines),
)


def run_checks(
    sweep: SweepData,
    checks: Sequence[tuple[str, Callable[[SweepData], list[CheckResult]]]] = CHECKS,
) -> list[CheckResult]:
    """Every check's lines; an exception inside a check becomes one ERROR line (logged)."""
    results: list[CheckResult] = []
    for check_id, check in checks:
        try:
            results += check(sweep)
        except Exception as error:
            logger.exception("check %s raised", check_id)
            results.append(
                CheckResult(
                    check_id,
                    "error",
                    f"check {check_id}",
                    "",
                    "",
                    "",
                    verdict="ERROR",
                    note=f"{type(error).__name__}: {error}",
                )
            )
    return results


def apply_holm(results: Sequence[CheckResult]) -> list[CheckResult]:
    """Holm-adjust the pending statistical lines together; set verdicts and smallest gaps."""
    pending = [i for i, r in enumerate(results) if r.verdict == "PENDING"]
    raw = [results[i].p_raw or 0.0 for i in pending]
    adjusted = holm_adjust(raw)
    ranks = {
        i: rank
        for rank, i in enumerate(sorted(pending, key=lambda j: results[j].p_raw or 0.0), start=1)
    }
    out = list(results)
    for i, p_holm in zip(pending, adjusted, strict=True):
        z = normal_quantile_two_sided(holm_threshold(ranks[i], len(pending), ALPHA))
        se = results[i].se_combined or 0.0
        out[i] = replace(
            results[i],
            p_holm=p_holm,
            verdict="DISAGREE" if p_holm < ALPHA else "PASS",
            smallest_gap=z * se,
        )
    return out


def overall_exit_code(results: Sequence[CheckResult]) -> int:
    """2 for any ERROR, else 1 for any DISAGREE, else 0."""
    verdicts = {r.verdict for r in results}
    if "ERROR" in verdicts or "PENDING" in verdicts:
        return 2
    return 1 if "DISAGREE" in verdicts else 0


def _number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}g}"


def render_line(r: CheckResult) -> str:
    """One report line in the plan's format."""
    if r.verdict in ("SKIPPED", "ERROR"):
        return f"{r.check_id}  {r.description} → {r.verdict} ({r.note})"
    if r.kind == "statistical":
        z = f", z {r.statistic:.3g}" if r.statistic is not None else ""
        reference = "#19" if "#19" in r.source else "exact"
        return (
            f"{r.check_id}  {r.description} — ours {r.ours}, {reference} {r.theirs} — "
            f"gap {_number(r.gap, 4)}{z}, "
            f"p {_number(r.p_raw)}, Holm p {_number(r.p_holm)} → {r.verdict} "
            f"(smallest gap it could flag: {_number(r.smallest_gap)})"
            + (f" [{r.note}]" if r.note else "")
        )
    return f"{r.check_id}  {r.description} — ours {r.ours}, published {r.theirs} → {r.verdict}" + (
        f" [{r.note}]" if r.note else ""
    )


def family_size(results: Sequence[CheckResult]) -> int:
    return sum(1 for r in results if r.kind == "statistical" and r.verdict in ("PASS", "DISAGREE"))


def summary_line(results: Sequence[CheckResult], exit_code: int) -> str:
    """'PASS 12, DISAGREE 0, SKIPPED 40, ERROR 0, INFO 6; exit 0'."""
    counts = {
        v: sum(1 for r in results if r.verdict == v)
        for v in ("PASS", "DISAGREE", "SKIPPED", "ERROR", "INFO")
    }
    return ", ".join(f"{k} {v}" for k, v in counts.items()) + f"; exit {exit_code}"


def _json_safe(row: dict[str, Any]) -> dict[str, Any]:
    """Infinite z or gap values (a share of exactly 0 or 1 everywhere) become strings."""
    return {
        k: (repr(v) if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()
    }


def report_files(results: Sequence[CheckResult], exit_code: int) -> dict[str, bytes]:
    """report.json and report.md. No timestamps: reruns give identical results."""
    body: dict[str, Any] = {
        "header": HEADER,
        "holm_family_size": family_size(results),
        "alpha": ALPHA,
        "exit_code": exit_code,
        "summary": summary_line(results, exit_code),
        "results": [_json_safe(asdict(r)) for r in results],
    }
    markdown = "\n".join(
        [
            "# Published checks",
            "",
            HEADER,
            "",
            f"Holm family size: {family_size(results)} (familywise α = {ALPHA}).",
            "",
            f"**{summary_line(results, exit_code)}**",
            "",
            *(f"- {render_line(r)}" for r in results),
            "",
        ]
    )
    return {
        "report.json": (json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
            "utf-8"
        ),
        "report.md": markdown.encode("utf-8"),
    }


def log_report_summary(folder: Path, results: Sequence[CheckResult], exit_code: int) -> None:
    """Log the verdict counts, every DISAGREE and ERROR line, and the report's folder."""
    logger.info("published checks: %s", summary_line(results, exit_code))
    for r in results:
        if r.verdict in ("DISAGREE", "ERROR"):
            logger.warning("%s", render_line(r))
    logger.info("report written to %s", folder)
