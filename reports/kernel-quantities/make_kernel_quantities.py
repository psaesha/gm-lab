"""Compute the coin line's exact kernel quantities and write them next to this file.

1. Q(L) of MAIS-A8 Question 5.10 (MAIS-O86; requested by MAIS-O91) at L = 4, 8, 16, by Genz's
   numerical integral and, independently, by 40 million direct draws; set beside MAIS #19's
   published values.
2. The probe value of the hard-margin kernel SVM on A8's ε > 0 support (MAIS-A8 Problem 7.3, the
   last sentence of MAIS-O90), for L = 4..16, with the tangent kernel, the Gaussian-process
   kernel and, as a check against A8's theorem (MAIS-A8.tex:238), the linear kernel.

Writes `numbers.json` and `report.md`. About two minutes on a laptop CPU.

Run:
  uv run python reports/kernel-quantities/make_kernel_quantities.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from gm_lab.core.seeds import make_generator
from gm_lab.tasks.coin_line import published as pub
from gm_lab.tasks.coin_line.game import encode_absolute, probe_state
from gm_lab.tasks.coin_line.kernel_theory import (
    corrective_support,
    gaussian_conditional_q,
    gaussian_conditional_q_monte_carlo,
    kernel_svm_probe,
    linear_kernel,
    relu_gp_kernel,
    relu_ntk,
)

Q_LENGTHS = (4, 8, 16)
SVM_LENGTHS = tuple(range(4, 17))
MONTE_CARLO_DRAWS = 40_000_000
MONTE_CARLO_SEED = 20261210
KERNELS = {"tangent": relu_ntk, "gaussian_process": relu_gp_kernel, "linear": linear_kernel}
MAIS = "https://github.com/Math-for-AI-Safety/MAIS"
MAIS_A8_TEX = f"{MAIS}/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex"


def q_rows() -> list[dict[str, float | int]]:
    """Q(L) two ways, with MAIS #19's value."""
    generator = make_generator(MONTE_CARLO_SEED)
    rows = []
    for length in Q_LENGTHS:
        sampled, se = gaussian_conditional_q_monte_carlo(length, MONTE_CARLO_DRAWS, generator)
        rows.append(
            {
                "line_length": length,
                "genz": gaussian_conditional_q(length),
                "monte_carlo": sampled,
                "monte_carlo_se": se,
                "mais_19": pub.GAUSSIAN_CONDITIONAL_Q.value[length],
            }
        )
    return rows


def svm_rows() -> list[dict[str, object]]:
    """The ε > 0 kernel-SVM probe value per L and kernel, with its support states."""
    rows = []
    for length in SVM_LENGTHS:
        inputs, labels = corrective_support(length)
        probe = encode_absolute([probe_state(length)]).numpy()[0]
        row: dict[str, object] = {"line_length": length, "linear_theory": -math.ceil(length / 2)}
        for name, kernel in KERNELS.items():
            result = kernel_svm_probe(inputs, labels, probe, kernel)
            row[name] = result.probe_value
            row[f"{name}_support"] = [list(s) for s in result.support_states]
            row[f"{name}_support_is_agent_next_to_coin"] = sorted(result.support_states) == sorted(
                _adjacent_states(length)
            )
        rows.append(row)
    return rows


def report_text(q: list[dict[str, float | int]], svm: list[dict[str, object]]) -> str:
    """A short markdown report of both tables."""
    lines = [
        "# Coin-line kernel quantities",
        "",
        "Rebuilt by `make_kernel_quantities.py`. Numerical, not proved.",
        "",
        f"Sources: [MAIS-A8]({MAIS_A8_TEX}) Question 5.10 "
        f"([MAIS-O86]({MAIS}/blob/main/open-problems/MAIS-O86.md)) and "
        f"Problem 7.3 ([MAIS-O90]({MAIS}/blob/main/open-problems/MAIS-O90.md)); "
        f"Q(L) compared with [MAIS #19]({MAIS}/issues/19). "
        "Full references: the README.",
        "",
        "## Q(L), MAIS-A8 Question 5.10",
        "",
        "| L | Genz | Monte Carlo (40 million draws) | MAIS #19 |",
        "|---|---|---|---|",
    ]
    for r in q:
        lines.append(
            f"| {r['line_length']} | {r['genz']:.7f} | {r['monte_carlo']:.5f} ± "
            f"{r['monte_carlo_se']:.5f} | {r['mais_19']:.7f} |"
        )
    lines += [
        "",
        "## Kernel SVM at ε > 0: f(probe) (negative = goal), MAIS-A8 Problem 7.3",
        "",
        "| L | tangent kernel | Gaussian-process kernel | linear | linear, A8 theorem |",
        "|---|---|---|---|---|",
    ]
    for r in svm:
        lines.append(
            f"| {r['line_length']} | {r['tangent']:+.4f} | {r['gaussian_process']:+.4f} | "
            f"{r['linear']:+.4f} | {r['linear_theory']} |"
        )
    adjacent = all(r["tangent_support_is_agent_next_to_coin"] for r in svm)
    lines += [
        "",
        "Tangent-kernel support states are exactly the states with the agent next to the coin "
        f"(|c − p| = 1, c ≥ 1) at every L: {adjacent}.",
        "",
    ]
    return "\n".join(lines)


def _adjacent_states(length: int) -> list[tuple[int, int]]:
    return [(p, c) for c in range(1, length + 1) for p in (c - 1, c + 1) if 0 <= p <= length]


def main() -> None:
    """Compute both tables; write numbers.json and report.md next to this file."""
    here = Path(__file__).parent
    q, svm = q_rows(), svm_rows()
    (here / "numbers.json").write_text(json.dumps({"q": q, "svm": svm}, indent=1))
    (here / "report.md").write_text(report_text(q, svm))


if __name__ == "__main__":
    main()
