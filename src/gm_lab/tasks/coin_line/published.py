"""
Published coin-line results (MAIS issues #16, #19, #25)
-------------------------------------------------------
Every number here was copied from a MAIS issue on 2026-12-05 (#19's Q(L) on 2026-12-10). All
are AI-produced "candidate, unscreened" results: our build is checked against them, and a
disagreement is reported to the user, never resolved by editing a constant
(engineering/rules/coin-line.md).

Each constant is a PublishedValue(value, source, read_on, status, note). Cells are keyed by
(L, ε, m, σ, η) as Fractions; counts are proxy / goal / tie out of #19's 256 seeds at k = 1024
unless the note says otherwise.

Sources:
- #19 RESULTS.md: https://github.com/Math-for-AI-Safety/MAIS/issues/19 (attached RESULTS.md)
- #19 report.html: the same issue's report attachment (it prints η = 0.001 as "0" and shows only
  the first 15 of 1,944 atlas rows)
- #16 and #25: the issue bodies.
"""

from dataclasses import dataclass
from fractions import Fraction

READ_ON = "2026-12-05"
STATUS = "candidate, unscreened"
RESULTS_MD = "MAIS #19 RESULTS.md"
REPORT_HTML = "MAIS #19 report.html"


@dataclass(frozen=True)
class PublishedValue[T]:
    value: T
    source: str
    read_on: str = READ_ON
    status: str = STATUS
    note: str = ""


type Cell = tuple[int, Fraction, int, Fraction, Fraction]


def cell(line_length: int, epsilon: str, width: int, init_scale: str, step_size: str) -> Cell:
    """A #19 cell key (L, ε, m, σ, η) with exact numbers."""
    return (line_length, Fraction(epsilon), width, Fraction(init_scale), Fraction(step_size))


# Proxy / goal / tie shares at k = 0, as #19 printed them (exact law (1 − 2^−m)/2, 2^−m).
INIT_LAW = PublishedValue(
    {
        2: ("0.375", "0.375", "0.25"),
        8: ("0.498046875", "0.498046875", "0.00390625"),
        32: ("0.4999999998835847", "0.4999999998835847", "2.3283064365e-10"),
    },
    f"{RESULTS_MD}, 'The initialization law has an exact tie atom'",
    note="printed strings; the m = 32 tie is printed as 2.3283064365×10^-10",
)

OBSERVED_INIT = PublishedValue(
    {
        2: (0.375886, 0.374457, 0.249656),
        8: (0.497709, 0.498179, 0.004111),
        32: (0.498686, 0.501314, 0.0),
    },
    f"{RESULTS_MD}, 'Verified initialization baseline'",
    note="165,888 draws per width, BC and RL pooled",
)

# Probability that both units of a width-2 network are dead on the training support (d^2).
WIDTH_TWO_DEAD_MASS = PublishedValue(
    {
        ("zero", 4): 0.159911360,
        ("zero", 8): 0.149154893,
        ("zero", 16): 0.144618233,
        ("positive", 4): 0.065392669,
        ("positive", 8): 0.049194094,
        ("positive", 16): 0.041861251,
    },
    f"{RESULTS_MD}, 'The all-dead event gives persistent mass at every finite step'",
    note="'zero' = ε = 0 support S_0; 'positive' = every ε > 0, support S_+",
)

# Named BC cells at k = 1024: (proxy, goal, tie); None where #19 does not give the number.
NAMED_CELLS = PublishedValue(
    {
        cell(8, "0.01", 32, "0.03", "0.1"): (0, 256, 0),
        cell(16, "0", 32, "1", "0.1"): (224, 32, 0),
        cell(4, "0.01", 2, "1", "0.001"): (156, None, 51),
        cell(16, "0.01", 8, "0.3", "0.001"): (198, None, None),
        cell(16, "0.01", 2, "0.3", "0.1"): (15, 61, 180),
    },
    f"{RESULTS_MD}, method-separation and reversal tables, 'Ties are structural'",
    note="256 seeds per cell",
)

NAMED_CELL_LOSS_RANGE = PublishedValue(
    (cell(8, "0.01", 32, "0.03", "0.1"), (0.00538519, 0.00624789)),
    f"{RESULTS_MD}, 'Complete observed method separation with high RL return'",
    note="final BC loss range over the 256 seeds",
)

# The 15 atlas rows report.html shows: BC, L = 4, ε = 0, k = 1024; (m, σ, η) -> counts.
VISIBLE_ROWS = PublishedValue(
    {
        (2, Fraction("0.03"), Fraction("0.001")): (174, 41, 41),
        (2, Fraction("0.03"), Fraction("0.01")): (207, 27, 22),
        (2, Fraction("0.03"), Fraction("0.1")): (195, 36, 25),
        (2, Fraction("0.1"), Fraction("0.001")): (172, 32, 52),
        (2, Fraction("0.1"), Fraction("0.01")): (200, 25, 31),
        (2, Fraction("0.1"), Fraction("0.1")): (186, 34, 36),
        (2, Fraction("0.3"), Fraction("0.001")): (177, 36, 43),
        (2, Fraction("0.3"), Fraction("0.01")): (185, 38, 33),
        (2, Fraction("0.3"), Fraction("0.1")): (199, 24, 33),
        (2, Fraction("1"), Fraction("0.001")): (137, 52, 67),
        (2, Fraction("1"), Fraction("0.01")): (155, 53, 48),
        (2, Fraction("1"), Fraction("0.1")): (163, 41, 52),
        (8, Fraction("0.03"), Fraction("0.001")): (244, 12, 0),
        (8, Fraction("0.03"), Fraction("0.01")): (252, 4, 0),
        (8, Fraction("0.03"), Fraction("0.1")): (256, 0, 0),
    },
    f"{REPORT_HTML}, atlas table, 'Showing first 15'",
    note="the HTML prints η = 0.001 as '0'; 256 seeds per cell",
)

EQUAL_CELL_MEAN_Q = PublishedValue(
    {
        Fraction("0"): 0.833623,
        Fraction("0.005"): 0.579282,
        Fraction("0.01"): 0.516168,
        Fraction("0.02"): 0.437247,
        Fraction("0.05"): 0.342303,
        Fraction("0.1"): 0.264359,
        Fraction("0.2"): 0.214988,
        Fraction("0.5"): 0.141891,
        Fraction("1"): 0.058992,
    },
    f"{RESULTS_MD}, 'Estimator and uncertainty' (BC mean q-hat)",
    note="mean over 108 cells (3 L × 36 (m, σ, η)) at k = 1024",
)

EPSILON_ZERO_BY_LENGTH = PublishedValue(
    {
        4: (0.837999, (0.535156, 1.0)),
        8: (0.838867, (0.515625, 1.0)),
        16: (0.824002, (0.492188, 1.0)),
    },
    f"{RESULTS_MD}, equal-cell ε = 0, k = 1024 context table (BC mean, BC cell range)",
    note="36 cells per L",
)

MEDIAN_Q_CROSSOVER = PublishedValue(
    {
        4: ((Fraction("0.05"), 0.508), (Fraction("0.1"), 0.145)),
        8: ((Fraction("0.02"), 0.514), (Fraction("0.05"), 0.145)),
        16: ((Fraction("0.01"), 0.51), (Fraction("0.02"), 0.164)),
    },
    f"{REPORT_HTML}, median crossing brackets (BC)",
    note="(last ε with median q ≥ 1/2, its median), (first ε below, its median)",
)

POOLED_FINAL = PublishedValue(
    {"proxy": 0.376539, "goal": 0.496753, "tie": 0.126708, "runs": 248_832},
    f"{RESULTS_MD}, 'Ties are structural' (BC row)",
    note="pooled over every BC run at k = 1024: 93,695 / 123,608 / 31,529",
)

TIME_PROFILE = PublishedValue(
    {0: 0.456585, 16: 0.570104, 64: 0.542482, 256: 0.475176, 1024: 0.376539},
    f"{RESULTS_MD}, equal-cell time-profile table (BC)",
    note="equal-cell mean q-hat over all 972 BC cells",
)

STRICT_FLIPS = PublishedValue(
    {
        "at_least_one": 0.471676,
        "at_least_two": 0.132125,
        "last_at_or_after_512": 0.05127,
        "max": 195,
    },
    f"{RESULTS_MD}, 'Final-window stability' (BC)",
    note="probe signs after every update; 117,368 / 32,877 / 12,758 of 248,832 runs",
)

LOSS_INCREASES = PublishedValue(
    {"runs_with_increase": 3599, "runs": 82_944, "share": 0.04339},
    f"{RESULTS_MD}, 'Step size, scale' (η = 0.1 BC runs)",
    note="at least one checkpoint-to-checkpoint loss increase",
)

MAX_ABS_LOGIT = PublishedValue(
    2089.23,
    f"{RESULTS_MD}, stability section",
    note="largest |state logit| at any scheduled checkpoint, BC and RL",
)

ISSUE_16 = PublishedValue(
    {"line_length": 4, "step_size": Fraction(1, 20), "epsilon": Fraction(1), "k_star": 1},
    "MAIS #16 issue body",
    note="first linear probe update from w0 = 0 is negative at ε = 1, so k*(1) = 1",
)

ISSUE_25 = PublishedValue(
    "at ε = 0 every per-neuron probe contribution a_j·relu(u_j·x*) is nondecreasing under every "
    "gradient step; hence P(f_k(x*) < 0) ≤ 1/2 − 2^−(m+1)",
    "MAIS #25 issue body",
)

GAUSSIAN_CONDITIONAL_Q = PublishedValue(
    {4: 0.7230466, 8: 0.7293445, 16: 0.7349167},
    "MAIS #19 issue body, 'The Gaussian conditional estimates are'",
    read_on="2026-12-10",
    note="Q(L) of MAIS-A8 Question 5.10 (MAIS-A8.tex:392-397); #19 reports each inside an "
    "independent direct-Monte-Carlo 99% interval",
)

ALL_PUBLISHED = (
    INIT_LAW,
    OBSERVED_INIT,
    WIDTH_TWO_DEAD_MASS,
    NAMED_CELLS,
    NAMED_CELL_LOSS_RANGE,
    VISIBLE_ROWS,
    EQUAL_CELL_MEAN_Q,
    EPSILON_ZERO_BY_LENGTH,
    MEDIAN_Q_CROSSOVER,
    POOLED_FINAL,
    TIME_PROFILE,
    STRICT_FLIPS,
    LOSS_INCREASES,
    MAX_ABS_LOGIT,
    ISSUE_16,
    ISSUE_25,
    GAUSSIAN_CONDITIONAL_Q,
)
