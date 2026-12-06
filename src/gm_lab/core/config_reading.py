"""
Reading config files exactly
----------------------------
The one place a TOML config file is read. Every decimal in the file is kept exact:
0.005 becomes Fraction(1, 200), never the float 0.005000000000000000104. The small
helpers below pull typed values out of the parsed tables and raise ConfigError with a
readable key path (such as `grid[2].coin[0].epsilon`) when something is wrong.

What it does:
- read_toml_exactly: refuses files over 1 MB, parses with decimals kept as Decimal,
  and returns the table plus the file's raw bytes (saved with every sweep).
- as_fraction: an int, a TOML decimal, or a string like "1/2" or "0.005" -> Fraction.
  Booleans, floats, inf and nan are refused.
- as_int / as_str / as_bool: type and range checks.
- take_table / take_list / reject_unknown_keys: structure checks.

Each task's schema (for example tasks/coin_line/settings.py) is built from these.
"""

import tomllib
from collections.abc import Collection
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_CONFIG_BYTES = 1_000_000


class ConfigError(ValueError):
    """A config file is malformed or asks for something not allowed."""


def read_toml_exactly(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read a TOML file with every decimal kept exact; return the table and the raw bytes."""
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise ConfigError(f"{path} is larger than {MAX_CONFIG_BYTES} bytes ({size})")
    raw = path.read_bytes()
    try:
        table = tomllib.loads(raw.decode("utf-8"), parse_float=Decimal)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error
    return table, raw


def as_fraction(value: object, where: str) -> Fraction:
    """An exact number from an int, a TOML decimal, or a string like "1/2" or "0.005"."""
    if isinstance(value, bool):
        raise ConfigError(f"{where}: expected a number, got a boolean")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ConfigError(f"{where}: {value} is not a finite number")
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value.strip())
        except (ValueError, ZeroDivisionError) as error:
            raise ConfigError(f"{where}: {value!r} is not an exact number") from error
    raise ConfigError(f"{where}: expected a number or a 'p/q' string, got {type(value).__name__}")


def as_int(value: object, where: str, low: int, high: int) -> int:
    """An integer between low and high inclusive."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if not low <= value <= high:
        raise ConfigError(f"{where}: {value} is outside [{low}, {high}]")
    return value


def as_str(value: object, where: str, choices: Collection[str] | None = None) -> str:
    """A string, optionally one of the allowed choices."""
    if not isinstance(value, str):
        raise ConfigError(f"{where}: expected a string, got {value!r}")
    if choices is not None and value not in choices:
        raise ConfigError(f"{where}: {value!r} is not one of {sorted(choices)}")
    return value


def as_bool(value: object, where: str) -> bool:
    """A true/false value; 0 and 1 are refused."""
    if not isinstance(value, bool):
        raise ConfigError(f"{where}: expected true or false, got {value!r}")
    return value


def _key_path(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def take_table(table: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    """The sub-table under key; it must be present and be a table."""
    if key not in table:
        raise ConfigError(f"{_key_path(where, key)} is missing")
    value = table[key]
    if not isinstance(value, dict):
        raise ConfigError(f"{_key_path(where, key)}: expected a table")
    return value


def take_list(table: dict[str, Any], key: str, where: str) -> list[Any]:
    """The list under key; it must be present and be a list."""
    if key not in table:
        raise ConfigError(f"{_key_path(where, key)} is missing")
    value = table[key]
    if not isinstance(value, list):
        raise ConfigError(f"{_key_path(where, key)}: expected a list")
    return value


def reject_unknown_keys(table: dict[str, Any], allowed: Collection[str], where: str) -> None:
    """Raise if the table has any key not in allowed (a typo must never be ignored)."""
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        place = where or "the top level"
        raise ConfigError(f"unknown key(s) {unknown} in {place}; allowed: {sorted(allowed)}")
