"""Layer 1: what a run records about itself: source hash, git state, environment, JSON."""

import json
import socket
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from gm_lab.core.run_identity import (
    canonical_json,
    collect_environment,
    hash_source_tree,
    read_git_state,
)


def _tree(root: Path) -> None:
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("x = 1\n")
    (root / "pkg" / "sub" / "b.py").write_text("y = 2\n")
    (root / "pkg" / "notes.md").write_text("hello\n")


def test_source_hash_changes_with_a_python_file_only(tmp_path: Path) -> None:
    _tree(tmp_path)
    before = hash_source_tree(tmp_path / "pkg")
    (tmp_path / "pkg" / "notes.md").write_text("changed\n")
    (tmp_path / "pkg" / "sub" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "sub" / "__pycache__" / "b.cpython-313.pyc").write_bytes(b"\0")
    assert hash_source_tree(tmp_path / "pkg") == before
    (tmp_path / "pkg" / "sub" / "b.py").write_text("y = 3\n")
    assert hash_source_tree(tmp_path / "pkg") != before


def test_source_hash_sees_a_renamed_file(tmp_path: Path) -> None:
    _tree(tmp_path)
    before = hash_source_tree(tmp_path / "pkg")
    (tmp_path / "pkg" / "a.py").rename(tmp_path / "pkg" / "c.py")
    assert hash_source_tree(tmp_path / "pkg") != before


def test_git_reads_no_commit_in_a_fresh_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    state = read_git_state(tmp_path)
    assert state.commit == "no-commit" and state.reason


def test_git_failure_outside_a_repo_is_recorded_not_raised(tmp_path: Path) -> None:
    state = read_git_state(tmp_path / "nowhere")
    assert state.commit == "no-commit" and state.reason


def test_git_reads_a_commit_and_dirtiness(tmp_path: Path) -> None:
    run = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f").write_text("1")
    subprocess.run([*run, "add", "f"], check=True)
    subprocess.run([*run, "commit", "-q", "-m", "x"], check=True)
    clean = read_git_state(tmp_path)
    assert len(clean.commit) == 40 and clean.dirty is False
    (tmp_path / "f").write_text("2")
    assert read_git_state(tmp_path).dirty is True


def test_environment_reads_back_threads_and_names_no_host_or_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(2)
    env = collect_environment("cpu", 2)
    assert env["threads_requested"] == 2 and env["threads"] == torch.get_num_threads() == 2
    assert env["torch"] == torch.__version__ and env["device"] == "cpu"
    text = json.dumps(env)
    assert socket.gethostname() not in text
    user = Path.home().name
    assert user not in text


def test_canonical_json_is_sorted_and_exact() -> None:
    data = {"b": Fraction(1, 200), "a": Decimal("0.005"), "c": (1, 2), "p": Path("x/y")}
    text = canonical_json(data)
    assert text == canonical_json(dict(reversed(list(data.items()))))
    assert json.loads(text) == {"a": "0.005", "b": "1/200", "c": [1, 2], "p": "x/y"}


def test_canonical_json_refuses_nan() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
