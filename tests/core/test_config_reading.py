"""Layer 2: the exact TOML reader and its parsing helpers."""

from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from gm_lab.core.config_reading import (
    MAX_CONFIG_BYTES,
    ConfigError,
    as_bool,
    as_fraction,
    as_int,
    as_str,
    read_toml_exactly,
    reject_unknown_keys,
    take_list,
    take_table,
)


def test_decimals_become_exact_fractions(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('a = 0.005\nb = "1/200"\nc = 0.1\n')
    table, raw = read_toml_exactly(path)
    assert raw == path.read_bytes()
    assert isinstance(table["a"], Decimal)
    assert as_fraction(table["a"], "a") == Fraction(1, 200)
    assert as_fraction(table["b"], "b") == Fraction(1, 200)
    assert as_fraction(table["c"], "c") == Fraction(1, 10)


def test_integers_and_decimal_strings_are_exact() -> None:
    assert as_fraction(3, "x") == Fraction(3)
    assert as_fraction("0.25", "x") == Fraction(1, 4)


@pytest.mark.parametrize("bad", ["inf", "nan", "-inf"])
def test_infinite_and_nan_numbers_are_refused(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(f"a = {bad}\n")
    table, _ = read_toml_exactly(path)
    with pytest.raises(ConfigError, match="a"):
        as_fraction(table["a"], "a")


@pytest.mark.parametrize("bad", [True, False, 0.5, "abc", "1/0", None, [1]])
def test_bools_floats_and_junk_are_refused_as_numbers(bad: object) -> None:
    with pytest.raises(ConfigError, match="grid\\[2\\]"):
        as_fraction(bad, "grid[2].init_scale")


def test_a_file_over_one_megabyte_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "big.toml"
    path.write_bytes(b"# " + b"x" * MAX_CONFIG_BYTES + b"\n")
    with pytest.raises(ConfigError, match="larger than"):
        read_toml_exactly(path)


def test_broken_toml_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("a = = 1\n")
    with pytest.raises(ConfigError, match="c.toml"):
        read_toml_exactly(path)


def test_mixed_type_arrays_parse(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('w = [0, "1/2", 0, 0.5]\n')
    table, _ = read_toml_exactly(path)
    assert [as_fraction(v, "w") for v in table["w"]] == [0, Fraction(1, 2), 0, Fraction(1, 2)]


def test_int_checks_type_and_range() -> None:
    assert as_int(5, "n", 1, 10) == 5
    with pytest.raises(ConfigError, match="n"):
        as_int(0, "n", 1, 10)
    with pytest.raises(ConfigError, match="n"):
        as_int(True, "n", 0, 10)
    with pytest.raises(ConfigError, match="n"):
        as_int(Decimal("1.0"), "n", 0, 10)


def test_str_checks_choices() -> None:
    assert as_str("cpu", "device", ("cpu", "cuda")) == "cpu"
    with pytest.raises(ConfigError, match="device"):
        as_str("tpu", "device", ("cpu", "cuda"))
    with pytest.raises(ConfigError, match="name"):
        as_str(3, "name")


def test_bool_refuses_non_bools() -> None:
    assert as_bool(True, "paired") is True
    with pytest.raises(ConfigError, match="paired"):
        as_bool(1, "paired")


def test_tables_lists_and_unknown_keys() -> None:
    table = {"seeds": {"n": 1}, "grid": [{"a": 1}], "x": 3}
    assert take_table(table, "seeds", "") == {"n": 1}
    assert take_list(table, "grid", "") == [{"a": 1}]
    with pytest.raises(ConfigError, match="missing"):
        take_table(table, "model", "")
    with pytest.raises(ConfigError, match="x"):
        take_table(table, "x", "")
    with pytest.raises(ConfigError, match="list"):
        take_list(table, "seeds", "")
    with pytest.raises(ConfigError, match="seedz"):
        reject_unknown_keys({"seedz": 1, "n": 2}, {"n"}, "seeds")
    reject_unknown_keys({"n": 2}, {"n", "m"}, "seeds")
