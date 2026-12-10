"""Layer 1/2: the coin-line config schema — every rule in plan D1 and D2."""

import re
from fractions import Fraction
from pathlib import Path

import pytest

from gm_lab.core.config_reading import ConfigError
from gm_lab.tasks.coin_line.game import A8EpsilonCoin, CoinWeightsCoin, RightShareCoin, resolve_coin
from gm_lab.tasks.coin_line.settings import (
    cell_key,
    cell_slug,
    expand_cells,
    load_sweep_config,
    sweep_key,
    sweep_record,
)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "coin_line"
SHIPPED = {
    "smoke": 28,
    "atlas-named": 20,
    "atlas-bc": 972,
    "o8-scan-width-8": 84,
    "o8-scan-width-32": 84,
    "o8-scan-width-128": 84,
    "o90-ntk-check": 24,
    "o90-ntk-pilot": 24,
}

BASE = """
schema = 1
name = "test"
description = "d"

[seeds]
run_seed = 1
n_seeds = 4
paired = true

[model]
kind = "two_layer_relu"
encoding = "absolute"

[training]
n_steps = 8
checkpoints = "doubling"

[runtime]
device = "cpu"
dtype = "float64"
threads = 1

[[grid]]
line_length = [4]
width = [2]
init_scale = [1]
step_size = [0.1]
coin = [ { mode = "a8_epsilon", epsilon = 0 } ]
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def _swap(old: str, new: str) -> str:
    assert BASE.count(old) == 1, old
    return BASE.replace(old, new)


@pytest.mark.parametrize(("name", "n_cells"), SHIPPED.items())
def test_the_shipped_configs_load_with_their_cell_counts(name: str, n_cells: int) -> None:
    config = load_sweep_config(CONFIG_DIR / f"{name}.toml")
    cells = expand_cells(config)
    assert config.name == name and len(cells) == n_cells
    works = [c.work_units for c in cells]
    assert works == sorted(works)
    assert [c.index for c in cells] == list(range(n_cells))


def test_loading_twice_gives_equal_cells() -> None:
    first = expand_cells(load_sweep_config(CONFIG_DIR / "smoke.toml"))
    second = expand_cells(load_sweep_config(CONFIG_DIR / "smoke.toml"))
    assert first == second


def test_the_base_config_loads(tmp_path: Path) -> None:
    config = load_sweep_config(_write(tmp_path, BASE))
    assert config.n_seeds == 4 and config.paired is True
    assert config.grid[0].step_sizes == (Fraction(1, 10),)


@pytest.mark.parametrize(
    ("old", "new", "where"),
    [
        ('description = "d"', 'description = "d"\ncolour = "red"', "colour"),
        ("paired = true", "paired = true\nextra = 1", "extra"),
        ('encoding = "absolute"', 'encoding = "absolute"\nbias = true', "bias"),
        ('checkpoints = "doubling"', 'checkpoints = "doubling"\nlr = 1', "lr"),
        ("threads = 1", "threads = 1\ngpu = 0", "gpu"),
        ("step_size = [0.1]", "step_size = [0.1]\nbatch = 4", "batch"),
        ("epsilon = 0 }", "epsilon = 0, extra = 1 }", "extra"),
        ("line_length = [4]", "line_length = [3]", "grid[0].line_length"),
        ("width = [2]", "width = [0]", "grid[0].width"),
        ("init_scale = [1]", "init_scale = [0]", "grid[0].init_scale"),
        ("step_size = [0.1]", "step_size = [-0.1]", "grid[0].step_size"),
        ("n_steps = 8", "n_steps = 1000", "training.n_steps"),
        ("epsilon = 0 }", "epsilon = 1.5 }", "grid[0].coin[0]"),
        ('dtype = "float64"', 'dtype = "float32"', "runtime.dtype"),
        ("width = [2]", "width = [2, 2]", "grid[0].width"),
        ('name = "test"', 'name = "a/b"', "name"),
        ('name = "test"', 'name = ".."', "name"),
        ('name = "test"', 'name = "has_underscore"', "name"),
        ("n_seeds = 4", "n_seeds = 1000000000", "seeds.n_seeds"),
        ("paired = true\n", "", "seeds.paired"),
        ("paired = true", "paired = 1", "seeds.paired"),
        ("schema = 1", "schema = 2", "schema"),
        ('kind = "two_layer_relu"', 'kind = "linear"', "model.kind"),
        ('encoding = "absolute"', 'encoding = "relative"', "model.encoding"),
        ("run_seed = 1", "run_seed = -1", "seeds.run_seed"),
        ('device = "cpu"', 'device = "tpu"', "runtime.device"),
        ("threads = 1", "threads = 0", "runtime.threads"),
        ("coin = [ { mode", "coin = [ { mood", "grid[0].coin[0]"),
        ('coin = [ { mode = "a8_epsilon", epsilon = 0 } ]', "coin = []", "grid[0].coin"),
    ],
)
def test_every_invalid_config_is_refused_with_its_key_path(
    tmp_path: Path, old: str, new: str, where: str
) -> None:
    with pytest.raises(ConfigError, match=re.escape(where)):
        load_sweep_config(_write(tmp_path, _swap(old, new)))


def test_right_share_below_the_reachable_range_is_refused_with_advice(tmp_path: Path) -> None:
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }', '{ mode = "right_share", right_share = 0.6 }'
    )
    with pytest.raises(ConfigError, match="5/8") as caught:
        load_sweep_config(_write(tmp_path, text))
    assert "coin_weights" in str(caught.value)
    text = text.replace("line_length = [4]", "line_length = [8]").replace("0.6", "0.5")
    with pytest.raises(ConfigError, match="9/16"):
        load_sweep_config(_write(tmp_path, text))


def test_right_share_must_be_reachable_at_every_line_length_in_its_block(tmp_path: Path) -> None:
    # 0.6 is reachable at L = 8 (lowest 9/16) but not at L = 4 (lowest 5/8)
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }', '{ mode = "right_share", right_share = 0.6 }'
    )
    text = text.replace("line_length = [4]", "line_length = [8, 4]")
    with pytest.raises(ConfigError, match="line length 4"):
        load_sweep_config(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ("[0.2, 0.2, 0.2, 0.2, 0.2]", "cell 0"),
        ("[0, 0.25, 0.25, 0.25, 0.24]", "sum"),
        ("[0, 0.5, 0.5]", "entries"),
        ("[0, -0.5, 0.5, 0.5, 0.5]", "non-negative"),
    ],
)
def test_bad_coin_weights_are_refused(tmp_path: Path, weights: str, message: str) -> None:
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }', f'{{ mode = "coin_weights", weights = {weights} }}'
    )
    with pytest.raises(ConfigError, match=message):
        load_sweep_config(_write(tmp_path, text))


def test_coin_weights_in_a_block_with_two_line_lengths_is_refused(tmp_path: Path) -> None:
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }',
        '{ mode = "coin_weights", weights = [0, 0.5, 0, 0, 0.5] }',
    )
    text = text.replace("line_length = [4]", "line_length = [4, 5]")
    with pytest.raises(ConfigError, match="entries"):
        load_sweep_config(_write(tmp_path, text))


def test_a_field_from_another_mode_is_refused(tmp_path: Path) -> None:
    text = _swap("epsilon = 0 }", "epsilon = 0, right_share = 0.9 }")
    with pytest.raises(ConfigError, match="right_share"):
        load_sweep_config(_write(tmp_path, text))


def test_duplicate_distribution_is_rejected(tmp_path: Path) -> None:
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }',
        '{ mode = "a8_epsilon", epsilon = "1/2" }, { mode = "right_share", right_share = "13/16" }',
    )
    with pytest.raises(ConfigError, match="same cell"):
        load_sweep_config(_write(tmp_path, text))


def test_duplicate_cells_across_blocks_are_rejected(tmp_path: Path) -> None:
    block = BASE[BASE.index("[[grid]]") :]
    with pytest.raises(ConfigError, match="same cell"):
        load_sweep_config(_write(tmp_path, BASE + block))


def test_too_much_memory_per_cell_is_refused(tmp_path: Path) -> None:
    text = _swap("width = [2]", "width = [4096]").replace("line_length = [4]", "line_length = [64]")
    text = text.replace("n_seeds = 4", "n_seeds = 65536")
    with pytest.raises(ConfigError, match="memory"):
        load_sweep_config(_write(tmp_path, text))


def test_right_share_13_16_at_line_4_is_epsilon_one_half() -> None:
    assert resolve_coin(RightShareCoin(Fraction(13, 16)), 4) == resolve_coin(
        A8EpsilonCoin(Fraction(1, 2)), 4
    )


def test_right_share_25_32_at_line_8_is_epsilon_one_half() -> None:
    assert resolve_coin(RightShareCoin(Fraction(25, 32)), 8) == resolve_coin(
        A8EpsilonCoin(Fraction(1, 2)), 8
    )


def test_right_share_one_is_epsilon_zero_and_five_eighths_is_epsilon_one() -> None:
    assert resolve_coin(RightShareCoin(Fraction(1)), 4) == resolve_coin(
        A8EpsilonCoin(Fraction(0)), 4
    )
    assert resolve_coin(RightShareCoin(Fraction(5, 8)), 4) == resolve_coin(
        A8EpsilonCoin(Fraction(1)), 4
    )


def test_half_at_cell_one_resolves_to_right_share_five_eighths() -> None:
    weights = tuple(Fraction(x) for x in ("0", "1/2", "0", "0", "1/2"))
    dist = resolve_coin(CoinWeightsCoin(weights), 4)
    cells = expand_cells(load_sweep_config(CONFIG_DIR / "smoke.toml"))
    match = [c for c in cells if c.distribution == dist]
    assert match and match[0].coin["right_share"] == "5/8" and match[0].coin["a8_epsilon"] is None


def test_mu_half_written_as_weights_is_recognised_as_epsilon_half(tmp_path: Path) -> None:
    weights = '[0, "1/8", "1/8", "1/8", "5/8"]'
    text = _swap(
        '{ mode = "a8_epsilon", epsilon = 0 }', f'{{ mode = "coin_weights", weights = {weights} }}'
    )
    cells = expand_cells(load_sweep_config(_write(tmp_path, text)))
    assert cells[0].coin["a8_epsilon"] == "1/2"


def test_scan_right_shares_record_their_exact_epsilon() -> None:
    cells = expand_cells(load_sweep_config(CONFIG_DIR / "o8-scan-width-8.toml"))
    found = {
        (c.line_length, c.coin["given"]["right_share"]): c.coin["a8_epsilon"]
        for c in cells
        if c.coin["mode"] == "right_share"
    }
    assert found[(4, "99/100")] == "2/75"
    assert found[(8, "7/10")] == "24/35"
    eps = {c.coin["a8_epsilon"] for c in cells if c.coin["mode"] == "a8_epsilon"}
    assert eps == {"0", "1/200", "1/100", "1/50", "1/20", "1/10", "1/5", "1/2", "1"}


def test_slugs_and_keys_are_safe_and_distinct() -> None:
    cells = expand_cells(load_sweep_config(CONFIG_DIR / "smoke.toml"))
    slugs = [cell_slug(c) for c in cells]
    assert all(re.fullmatch(r"[A-Za-z0-9.-]+", s) for s in slugs)
    assert len({cell_key(c) for c in cells}) == len(cells)
    assert len(set(slugs)) == len(cells)
    first = next(
        c for c in cells if c.line_length == 4 and c.width == 2 and c.coin["mode"] == "a8_epsilon"
    )
    assert cell_slug(first).startswith("L4-m2-s0.3-h0.1-eps")


def test_sweep_key_ignores_description_and_threads_only(tmp_path: Path) -> None:
    versions = {"python": "3.13", "torch": "x", "numpy": "y"}
    base = sweep_key(load_sweep_config(_write(tmp_path, BASE)), "src", versions)
    same = _swap('description = "d"', 'description = "other"').replace("threads = 1", "threads = 2")
    assert sweep_key(load_sweep_config(_write(tmp_path, same)), "src", versions) == base
    other = _swap("n_seeds = 4", "n_seeds = 5")
    assert sweep_key(load_sweep_config(_write(tmp_path, other)), "src", versions) != base
    assert sweep_key(load_sweep_config(_write(tmp_path, BASE)), "src2", versions) != base
    assert (
        sweep_key(load_sweep_config(_write(tmp_path, BASE)), "src", {**versions, "torch": "z"})
        != base
    )


def test_sweep_record_lists_every_cell_with_its_coin_record(tmp_path: Path) -> None:
    config = load_sweep_config(CONFIG_DIR / "smoke.toml")
    record = sweep_record(config, "src", {"python": "3.13"})
    assert len(record["cells"]) == 28
    entry = record["cells"][0]
    assert {
        "index",
        "slug",
        "cell_key",
        "work_units",
        "coin",
        "n_seeds",
        "checkpoint_steps",
    } <= set(entry)
    assert entry["checkpoint_steps"] == [0, 1, 2, 4, 8, 16, 32, 64]
    assert "description" not in str(record["config"]) and "threads" not in str(record["config"])
