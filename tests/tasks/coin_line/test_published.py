"""Layer 2 (published): the constants copied from MAIS #19, #16 and #25 hold together.

A failure here is reported to the user, never edited away (engineering/rules/coin-line.md).
"""

from fractions import Fraction
from typing import Any

import pytest

from gm_lab.readouts.dead_units import dead_unit_probability
from gm_lab.tasks.coin_line.game import a8_coin_distribution, encode_absolute, training_states
from gm_lab.tasks.coin_line.published import (
    ALL_PUBLISHED,
    GAUSSIAN_CONDITIONAL_Q,
    INIT_LAW,
    NAMED_CELLS,
    READ_ON,
    STATUS,
    VISIBLE_ROWS,
    WIDTH_TWO_DEAD_MASS,
)

pytestmark = pytest.mark.published

DEAD_MASS_TOL = 5e-10


@pytest.mark.parametrize(("support", "line_length"), list(WIDTH_TWO_DEAD_MASS.value))
def test_dead_masses_match_the_exact_formula(support: str, line_length: int) -> None:
    epsilon = Fraction(0) if support == "zero" else Fraction(1, 2)
    states = training_states(a8_coin_distribution(line_length, epsilon))
    d = dead_unit_probability(encode_absolute([(s.agent, s.coin) for s in states]))
    assert abs(d**2 - WIDTH_TWO_DEAD_MASS.value[(support, line_length)]) < DEAD_MASS_TOL


@pytest.mark.parametrize("width", [2, 8, 32])
def test_init_law_table_rounds_from_the_exact_law(width: int) -> None:
    proxy, goal, tie = INIT_LAW.value[width]
    exact_proxy = (1 - Fraction(1, 2**width)) / 2
    exact_tie = Fraction(1, 2**width)
    for printed, exact in ((proxy, exact_proxy), (goal, exact_proxy), (tie, exact_tie)):
        mantissa = printed.split("e")[0]
        digits = len(mantissa.split(".")[1]) if "." in mantissa else 0
        exponent = int(printed.split("e")[1]) if "e" in printed else 0
        assert abs(float(printed) - float(exact)) <= 0.5 * 10.0 ** (exponent - digits)


def test_counts_sum_to_256_wherever_all_three_are_given() -> None:
    triples: list[Any] = [*NAMED_CELLS.value.values(), *VISIBLE_ROWS.value.values()]
    for triple in triples:
        if None not in triple:
            assert sum(triple) == 256


def test_every_constant_has_a_source_and_the_date() -> None:
    read_later = {id(GAUSSIAN_CONDITIONAL_Q): "2026-12-10"}
    assert READ_ON == "2026-12-05"
    for constant in ALL_PUBLISHED:
        assert constant.source and constant.read_on == read_later.get(id(constant), READ_ON)
        assert constant.status == STATUS == "candidate, unscreened"
