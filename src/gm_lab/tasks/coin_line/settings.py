"""
Coin-line sweep configs
-----------------------
Parses a coin-line TOML config into a frozen SweepConfig and expands it into cells. Every rule
is checked here, once; nothing downstream sees a raw dict.

The file (see configs/coin_line/smoke.toml for a full example):
- top level: schema = 1, name (lower-case letters, digits and hyphens; it names a folder),
  description.
- [seeds] run_seed (0 ≤ x < 2^63), n_seeds (1..65,536), paired (true: every cell of a width
  shares its starting draws; false: each cell draws its own, as MAIS #19 did).
- [model] kind = "two_layer_relu", encoding = "absolute" (the only values in this version).
- [training] n_steps (a power of two up to 2^24), checkpoints = "doubling".
- [runtime] device ("cpu" or "cuda"), dtype = "float64", threads (1..cpu count).
- The file's bytes are kept as SweepConfig.config_bytes (saved as the sweep's sweep.toml); they
  are not part of any key.
- [[grid]] blocks, each a full product of line_length (4..64), width (1..4,096),
  init_scale (0 < σ ≤ 100), step_size (0 < η ≤ 1,000) and coin (a list of coin tables):
    { mode = "a8_epsilon",   epsilon = ε }        ε in [0, 1]
    { mode = "right_share",  right_share = s }    s reachable by A8's ε at every L in the block
    { mode = "coin_weights", weights = [...] }    L+1 entries, cell 0 zero, summing to 1
  Numbers may be integers, decimals or "p/q" strings; all are kept exact.

Whole-file rules: unknown keys are refused everywhere; lists are non-empty with no repeats;
no two cells may be the same (L, width, σ, η, coin distribution), even if written in two
different coin modes; at most 10,000 cells; at most 4 GB of working memory per cell.
Errors are ConfigError naming the key path, e.g. "grid[1].coin[0]".

Cells:
- expand_cells(config): every cell, sorted cheapest first (ties keep file order), indexed
  0.. after sorting. Each cell carries its exact coin distribution and coin record.
- cell_slug(cell): a readable folder-name part, e.g. "L4-m2-s0.3-h0.1-eps0.5".
- cell_key(cell): SHA-256 of (L, width, σ, η, distribution) — what makes two cells the same.
- sweep_key(config, source_hash, versions): SHA-256 of everything that changes results —
  the config except description and threads, the source hash and the library versions.
- sweep_record(config, source_hash, versions): the contents of the sweep's sweep.json.
- check_game_for_cells(cells): MAIS-A8's game check for every line length and distribution.
"""

import hashlib
import itertools
import os
import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from gm_lab.core.config_reading import (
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
from gm_lab.core.run_identity import canonical_json, fraction_text
from gm_lab.tasks.coin_line.game import (
    A8EpsilonCoin,
    CoinDistribution,
    CoinSetting,
    CoinWeightsCoin,
    GameCheckFailed,
    RightShareCoin,
    check_game_matches_a8,
    coin_record,
    resolve_coin,
    training_states,
)
from gm_lab.tasks.coin_line.run_costs import cell_peak_tensor_bytes, cell_work_units
from gm_lab.training.schedule import doubling_checkpoints

SCHEMA_VERSION = 1
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
MAX_CELLS = 10_000
MAX_CELL_BYTES = 4 * 10**9
LINE_LENGTH_RANGE = (4, 64)
WIDTH_RANGE = (1, 4096)
N_SEEDS_RANGE = (1, 65_536)
MAX_N_STEPS = 2**24
MAX_INIT_SCALE = Fraction(100)
MAX_STEP_SIZE = Fraction(1000)
RUN_SEED_LIMIT = 2**63
MODEL_KINDS = ("two_layer_relu",)
ENCODINGS = ("absolute",)
CHECKPOINT_SCHEMES = ("doubling",)
DEVICES = ("cpu", "cuda")
DTYPES = ("float64",)
COIN_FIELDS = {
    "a8_epsilon": ("epsilon",),
    "right_share": ("right_share",),
    "coin_weights": ("weights",),
}


@dataclass(frozen=True)
class GridBlock:
    line_lengths: tuple[int, ...]
    widths: tuple[int, ...]
    init_scales: tuple[Fraction, ...]
    step_sizes: tuple[Fraction, ...]
    coins: tuple[CoinSetting, ...]


@dataclass(frozen=True)
class SweepConfig:
    schema: int
    name: str
    description: str
    run_seed: int
    n_seeds: int
    paired: bool
    model_kind: str
    encoding: str
    n_steps: int
    checkpoints: str
    device: str
    dtype: str
    threads: int
    grid: tuple[GridBlock, ...]
    config_bytes: bytes = field(default=b"", compare=False, repr=False)


@dataclass(frozen=True)
class CellConfig:
    """One (L, width, σ, η, coin) cell of a sweep; coin is the cell's full coin record."""

    index: int
    line_length: int
    width: int
    init_scale: Fraction
    step_size: Fraction
    setting: CoinSetting
    distribution: CoinDistribution
    n_training_states: int
    work_units: int
    coin: dict[str, Any]
    slug: str
    key: str


def _non_empty_list(table: dict[str, Any], key: str, where: str) -> list[Any]:
    values = take_list(table, key, where)
    path = f"{where}.{key}"
    if not values:
        raise ConfigError(f"{path} must not be empty")
    return values


def _no_repeats[T](values: list[T], path: str) -> tuple[T, ...]:
    if len(set(values)) != len(values):
        raise ConfigError(f"{path} repeats a value")
    return tuple(values)


def _exact_in_range(value: object, path: str, high: Fraction) -> Fraction:
    number = as_fraction(value, path)
    if not 0 < number <= high:
        raise ConfigError(f"{path}: {number} is outside (0, {high}]")
    return number


def _parse_coin(table: object, path: str) -> CoinSetting:
    if not isinstance(table, dict):
        raise ConfigError(f'{path}: expected a table like {{ mode = "a8_epsilon", epsilon = 0 }}')
    mode = as_str(table.get("mode"), f"{path}.mode", COIN_FIELDS)
    reject_unknown_keys(table, ("mode", *COIN_FIELDS[mode]), path)
    if mode == "a8_epsilon":
        epsilon = as_fraction(table.get("epsilon"), f"{path}.epsilon")
        if not 0 <= epsilon <= 1:
            raise ConfigError(f"{path}: epsilon {epsilon} is outside [0, 1]")
        return A8EpsilonCoin(epsilon)
    if mode == "right_share":
        return RightShareCoin(as_fraction(table.get("right_share"), f"{path}.right_share"))
    weights = take_list(table, "weights", path)
    return CoinWeightsCoin(
        tuple(as_fraction(w, f"{path}.weights[{i}]") for i, w in enumerate(weights))
    )


def _parse_block(table: object, where: str) -> GridBlock:
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: expected a table")
    reject_unknown_keys(table, ("line_length", "width", "init_scale", "step_size", "coin"), where)
    lines = [
        as_int(v, f"{where}.line_length", *LINE_LENGTH_RANGE)
        for v in _non_empty_list(table, "line_length", where)
    ]
    widths = [
        as_int(v, f"{where}.width", *WIDTH_RANGE) for v in _non_empty_list(table, "width", where)
    ]
    scales = [
        _exact_in_range(v, f"{where}.init_scale", MAX_INIT_SCALE)
        for v in _non_empty_list(table, "init_scale", where)
    ]
    steps = [
        _exact_in_range(v, f"{where}.step_size", MAX_STEP_SIZE)
        for v in _non_empty_list(table, "step_size", where)
    ]
    coins = [
        _parse_coin(c, f"{where}.coin[{i}]")
        for i, c in enumerate(_non_empty_list(table, "coin", where))
    ]
    block = GridBlock(
        line_lengths=_no_repeats(lines, f"{where}.line_length"),
        widths=_no_repeats(widths, f"{where}.width"),
        init_scales=_no_repeats(scales, f"{where}.init_scale"),
        step_sizes=_no_repeats(steps, f"{where}.step_size"),
        coins=_no_repeats(coins, f"{where}.coin"),
    )
    for i, coin in enumerate(block.coins):
        for line_length in block.line_lengths:
            try:
                resolve_coin(coin, line_length)
            except ValueError as error:
                raise ConfigError(
                    f"{where}.coin[{i}] at line length {line_length}: {error}"
                ) from error
    return block


def _parse_config(table: dict[str, Any]) -> SweepConfig:
    reject_unknown_keys(
        table,
        ("schema", "name", "description", "seeds", "model", "training", "runtime", "grid"),
        "",
    )
    schema = as_int(table.get("schema"), "schema", SCHEMA_VERSION, SCHEMA_VERSION)
    name = as_str(table.get("name"), "name")
    if not NAME_PATTERN.fullmatch(name):
        raise ConfigError(
            f"name: {name!r} must be lower-case letters, digits and hyphens (it names a folder)"
        )
    description = as_str(table.get("description"), "description")

    seeds = take_table(table, "seeds", "")
    reject_unknown_keys(seeds, ("run_seed", "n_seeds", "paired"), "seeds")
    run_seed = as_int(seeds.get("run_seed"), "seeds.run_seed", 0, RUN_SEED_LIMIT - 1)
    n_seeds = as_int(seeds.get("n_seeds"), "seeds.n_seeds", *N_SEEDS_RANGE)
    paired = as_bool(seeds.get("paired"), "seeds.paired")

    model = take_table(table, "model", "")
    reject_unknown_keys(model, ("kind", "encoding"), "model")
    kind = as_str(model.get("kind"), "model.kind", MODEL_KINDS)
    encoding = as_str(model.get("encoding"), "model.encoding", ENCODINGS)

    training = take_table(table, "training", "")
    reject_unknown_keys(training, ("n_steps", "checkpoints"), "training")
    n_steps = as_int(training.get("n_steps"), "training.n_steps", 1, MAX_N_STEPS)
    if n_steps & (n_steps - 1):
        raise ConfigError(f"training.n_steps: {n_steps} is not a power of two")
    checkpoints = as_str(training.get("checkpoints"), "training.checkpoints", CHECKPOINT_SCHEMES)

    runtime = take_table(table, "runtime", "")
    reject_unknown_keys(runtime, ("device", "dtype", "threads"), "runtime")
    device = as_str(runtime.get("device"), "runtime.device", DEVICES)
    dtype = as_str(runtime.get("dtype"), "runtime.dtype", DTYPES)
    threads = as_int(runtime.get("threads"), "runtime.threads", 1, os.cpu_count() or 1)

    blocks = take_list(table, "grid", "")
    if not blocks:
        raise ConfigError("grid: at least one [[grid]] block is needed")
    grid = tuple(_parse_block(b, f"grid[{i}]") for i, b in enumerate(blocks))
    return SweepConfig(
        schema, name, description, run_seed, n_seeds, paired, kind, encoding,
        n_steps, checkpoints, device, dtype, threads, grid,
    )  # fmt: skip


def _setting_record(setting: CoinSetting) -> dict[str, Any]:
    match setting:
        case A8EpsilonCoin(epsilon=epsilon):
            return {"mode": "a8_epsilon", "given": {"epsilon": fraction_text(epsilon)}}
        case RightShareCoin(right_share=share):
            return {"mode": "right_share", "given": {"right_share": fraction_text(share)}}
        case CoinWeightsCoin(weights=weights):
            return {
                "mode": "coin_weights",
                "given": {"weights": [fraction_text(w) for w in weights]},
            }


def _number_part(value: Fraction) -> str:
    return format(float(value), "g").replace("+", "")


def _coin_part(setting: CoinSetting, dist: CoinDistribution) -> str:
    match setting:
        case A8EpsilonCoin(epsilon=epsilon):
            return f"eps{_number_part(epsilon)}"
        case RightShareCoin(right_share=share):
            return f"right{_number_part(share)}"
        case CoinWeightsCoin():
            digest = hashlib.sha256(
                canonical_json([fraction_text(p) for p in dist.probabilities])
            ).hexdigest()
            return f"weights-{digest[:6]}"


def _identity_of(
    line_length: int, width: int, scale: Fraction, step: Fraction, dist: CoinDistribution
) -> dict[str, Any]:
    return {
        "line_length": line_length,
        "width": width,
        "init_scale": fraction_text(scale),
        "step_size": fraction_text(step),
        "distribution": [fraction_text(p) for p in dist.probabilities],
    }


def _key_of(
    line_length: int, width: int, scale: Fraction, step: Fraction, dist: CoinDistribution
) -> str:
    identity = _identity_of(line_length, width, scale, step, dist)
    return hashlib.sha256(canonical_json(identity)).hexdigest()


def cell_key(cell: CellConfig) -> str:
    """SHA-256 of what makes a cell what it is: (L, width, σ, η, distribution)."""
    return _key_of(cell.line_length, cell.width, cell.init_scale, cell.step_size, cell.distribution)


def cell_slug(cell: CellConfig) -> str:
    """A readable folder-name part, e.g. "L4-m2-s0.3-h0.1-eps0.5"."""
    return cell.slug


def expand_cells(config: SweepConfig) -> tuple[CellConfig, ...]:
    """Every cell of the config, cheapest first, with its exact coin distribution."""
    expanded: list[
        tuple[int, int, int, Fraction, Fraction, CoinSetting, CoinDistribution, int]
    ] = []
    for block in config.grid:
        for line_length, width, scale, step, setting in itertools.product(
            block.line_lengths, block.widths, block.init_scales, block.step_sizes, block.coins
        ):
            dist = resolve_coin(setting, line_length)
            n_states = len(training_states(dist))
            work = cell_work_units(config.n_seeds, config.n_steps, width, n_states, line_length)
            expanded.append((work, line_length, width, scale, step, setting, dist, n_states))
    expanded.sort(key=lambda item: item[0])
    cells: list[CellConfig] = []
    for index, (work, line_length, width, scale, step, setting, dist, n_states) in enumerate(
        expanded
    ):
        coin = {**_setting_record(setting), **coin_record(dist)}
        numbers = f"L{line_length}-m{width}-s{_number_part(scale)}-h{_number_part(step)}"
        slug = f"{numbers}-{_coin_part(setting, dist)}"
        key = _key_of(line_length, width, scale, step, dist)
        cells.append(
            CellConfig(
                index,
                line_length,
                width,
                scale,
                step,
                setting,
                dist,
                n_states,
                work,
                coin,
                slug,
                key,
            )
        )
    return tuple(cells)


def _check_whole_file(config: SweepConfig, cells: tuple[CellConfig, ...]) -> None:
    if len(cells) > MAX_CELLS:
        raise ConfigError(f"the config expands to {len(cells)} cells; the limit is {MAX_CELLS}")
    seen: dict[str, CellConfig] = {}
    for cell in cells:
        if cell.key in seen:
            raise ConfigError(
                f"two coin settings give the same cell: {seen[cell.key].slug} and {cell.slug} "
                "(same line length, width, init scale, step size and coin distribution)"
            )
        seen[cell.key] = cell
        peak = cell_peak_tensor_bytes(
            config.n_seeds, cell.width, cell.n_training_states, cell.line_length
        )
        if peak > MAX_CELL_BYTES:
            raise ConfigError(
                f"cell {cell.slug} needs about {peak / 1e9:.1f} GB of memory; the limit is 4 GB"
            )


def load_sweep_config(path: Path) -> SweepConfig:
    """Read and check a coin-line config file; raises ConfigError naming the bad key."""
    table, raw = read_toml_exactly(path)
    try:
        config = replace(_parse_config(table), config_bytes=raw)
    except ConfigError as error:
        raise ConfigError(f"{path.name}: {error}") from error
    try:
        _check_whole_file(config, expand_cells(config))
    except ConfigError as error:
        raise ConfigError(f"{path.name}: {error}") from error
    return config


def _block_record(block: GridBlock) -> dict[str, Any]:
    return {
        "line_length": list(block.line_lengths),
        "width": list(block.widths),
        "init_scale": [fraction_text(s) for s in block.init_scales],
        "step_size": [fraction_text(s) for s in block.step_sizes],
        "coin": [_setting_record(c) for c in block.coins],
    }


def result_affecting_config(config: SweepConfig) -> dict[str, Any]:
    """Everything in the config that can change a result: all but description and threads."""
    return {
        "schema": config.schema,
        "name": config.name,
        "seeds": {"run_seed": config.run_seed, "n_seeds": config.n_seeds, "paired": config.paired},
        "model": {"kind": config.model_kind, "encoding": config.encoding},
        "training": {"n_steps": config.n_steps, "checkpoints": config.checkpoints},
        "runtime": {"device": config.device, "dtype": config.dtype},
        "grid": [_block_record(b) for b in config.grid],
    }


def sweep_key(config: SweepConfig, source_hash: str, versions: dict[str, str]) -> str:
    """SHA-256 of the result-affecting config, the source hash and the library versions."""
    material = {
        "config": result_affecting_config(config),
        "source_hash": source_hash,
        "versions": versions,
    }
    return hashlib.sha256(canonical_json(material)).hexdigest()


def cell_entry(config: SweepConfig, cell: CellConfig) -> dict[str, Any]:
    """One cell's line in sweep.json: what it is, its keys, its cost and its record shapes."""
    return {
        "index": cell.index,
        "slug": cell.slug,
        "cell_key": cell.key,
        "work_units": cell.work_units,
        "line_length": cell.line_length,
        "width": cell.width,
        "init_scale": fraction_text(cell.init_scale),
        "step_size": fraction_text(cell.step_size),
        "n_training_states": cell.n_training_states,
        "n_seeds": config.n_seeds,
        "n_steps": config.n_steps,
        "checkpoint_steps": list(doubling_checkpoints(config.n_steps, (config.n_steps,))),
        "coin": cell.coin,
    }


def sweep_record(config: SweepConfig, source_hash: str, versions: dict[str, str]) -> dict[str, Any]:
    """The contents of sweep.json: the key, the config that sets it, and every cell in order."""
    return {
        "sweep_key": sweep_key(config, source_hash, versions),
        "name": config.name,
        "config": result_affecting_config(config),
        "source_hash": source_hash,
        "versions": versions,
        "cells": [cell_entry(config, cell) for cell in expand_cells(config)],
    }


def check_game_for_cells(cells: tuple[CellConfig, ...]) -> None:
    """MAIS-A8's game check at every line length, with every coin distribution the cells use."""
    by_length: dict[int, list[CoinDistribution]] = {}
    for cell in cells:
        by_length.setdefault(cell.line_length, []).append(cell.distribution)
    problems: list[str] = []
    for line_length in sorted(by_length):
        try:
            check_game_matches_a8(line_length, by_length[line_length])
        except GameCheckFailed as error:
            problems.append(str(error))
    if problems:
        raise GameCheckFailed(" | ".join(problems))
