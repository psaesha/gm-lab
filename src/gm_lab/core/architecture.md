# Core

## Overview

Plumbing that knows no task: reading configs exactly, seeds and generators, write-once run and sweep folders, what a
run records about itself, the runtime (dtype, threads, device), logging, and time-left arithmetic. Every experiment
uses these, and nothing in `core/` imports from `tasks/`, `models/` or `experiments/`. `run_folder.py` is the only code
that writes into `results/`. `config_reading.py` is the only code that reads a config file.

## Submodule map

| Module | What it does | Used by |
|---|---|---|
| `config_reading.py` | reads TOML with decimals kept exact; typed field helpers raising `ConfigError` with a key path | each task's settings schema |
| `seeds.py` | `derive_seed(run_seed, *labels)`, `make_generator(seed)` | models (start draws) |
| `run_folder.py` | write-once folders and files, guarded status moves, verification, the sweep lock | sweep folder, cell, report steps |
| `sweep_folder.py` | the sweep container: records, invocations, output folders | baseline flow, report steps |
| `run_identity.py` | source hash, git state, environment, library versions, canonical JSON | sweep and cell identity |
| `runtime.py` | `DTYPE` (float64), `pin_threads`, `pick_device`, package and repo roots | everything that makes tensors |
| `logging_setup.py` | console setup once, `bind_run_id`, `log_to_file` | every `main()` and flow |
| `progress.py` | time left from work units | sweep progress |

---

## Submodule: config reading

### Purpose
Make sure a config means exactly what it says. 0.005 becomes Fraction(1, 200), never a float. A typo'd key is
refused rather than ignored.

### Helpers
- `read_toml_exactly(path)` refuses files over 1 MB, parses with decimals kept as `Decimal`, and returns the table
  plus the raw bytes.
- `as_fraction` accepts an int, a TOML decimal, or a string like "1/2" or "0.005". It refuses booleans, floats, inf
  and nan.
- `as_int`, `as_str` and `as_bool` check types and ranges. `take_table`, `take_list` and `reject_unknown_keys` check
  structure.
- All of these raise `ConfigError("grid[2].coin[0].epsilon: …")`.

## Submodule: seeds

`derive_seed(run_seed, *labels)` is a 63-bit integer from SHA-256 of `"gm_lab-seed-v1|<run_seed>|<label>|…"`. It is
the same on every machine and Python version. Python's salted `hash()` is never used. Labels say what a seed is for,
e.g. `("init", "width=8", "seed_index=7")`. `make_generator(seed)` is a CPU `torch.Generator`. No code uses global
random state. The trainer takes no generator at all, because training is deterministic given its start.

## Submodule: run folders (the write-once contract)

### Flow (English) — the life of one run folder
1. `create_folder_once(parent, name)` makes the folder, and fails if it exists.
2. The identity file is written with `write_file_once`, then `mark_run_running` writes the status `running`.
3. Result files are written with `write_file_once`. Each write goes to a temp file, is fsynced and made read-only,
   then hard-linked to its final name (which fails if the name exists). The temp file is removed and the folder
   fsynced. The function returns the SHA-256.
4. `mark_run_complete` moves running → complete, recording every result file's hash. On an error, `mark_run_failed`
   moves running → failed (or no status → failed) with the reason.
5. Readers call `verify_complete`: complete, and every recorded file still has its recorded hash.

### Helpers
- Status moves are guarded by the current state. Anything else raises `StatusError`. Replacements are atomic and
  followed by a folder fsync.
- `try_mark_run_failed` is for error handlers: it logs instead of raising, so the original error survives.
- `read_status` gives state "none" for a missing or unreadable status. Such a folder is abandoned and never read.
- `sweep_lock(folder)` takes an exclusive, non-blocking flock on `folder/.lock`. A second holder gets `SweepLocked`.
  The kernel releases the lock when the holder dies.
- `utc_stamp(at)` gives microsecond UTC stamps, so attempt folders never collide in practice. A collision is refused,
  never overwritten.

### Failure modes & reruns
- **A crash mid-write** leaves no file under the final name (temp-then-link).
- **A crash after the folder is made but before status** leaves state "none", which counts as abandoned.
- **A crash mid-run** leaves `running`, which also counts as abandoned. No reader trusts it, and the next run makes a
  new attempt folder beside it.
- **A file edited after completion** fails `verify_complete`, so the folder is "damaged", never read and never
  touched.
- **Nothing in gm-lab deletes or edits a run.** Cleaning up old attempts is a person's decision.

## Submodule: sweep folders

A sweep lives at `results/<task>/sweeps/<config name>/<sweep key 12 hex>/`. It holds `.lock`, `sweep.json` (the
resolved config, keys and ordered cells), `sweep.toml` (the first invocation's config bytes), `cells/` (one run folder
per cell attempt) and `invocations/` (`<stamp>-start.json`, `<stamp>-end.json`, `<stamp>.log`).
- The container may already exist, since a rerun resumes into it. Every file inside is written once.
- `save_or_verify_sweep_records` writes the records when they are missing, each on its own, so a crash between them
  is repaired next time. When they exist, they must match byte for byte, else `SweepRecordMismatch`.
- `make_output_folder` makes the new folder for tables and checks: `results/<task>/<kind>/<name>-<key 12>-<stamp>/`.
- **Keys.** The sweep key is SHA-256 over the result-affecting config, the source hash and the library versions, so
  any code edit makes a new sweep folder. A cell key is SHA-256 over the cell's settings and exact coin distribution.
- **Resume** happens in `analysis/load_runs.py` and the coin-line sweep steps. Each cell's attempt folders are sorted
  into verified, damaged, abandoned and failed. A cell is done with exactly one verified folder, and two raise
  `AmbiguousCell`.

## Submodule: identity, runtime and logging
- `hash_source_tree` covers every `*.py` path and its bytes, in sorted order. `read_git_state` gives the commit and
  dirty flag, with a 5 s timeout; it never raises, and records "no-commit" with the reason.
  `collect_environment` records the versions, platform, device and the threads read back, with no host or user name.
  `canonical_json` sorts keys, writes Fractions as "p/q" and refuses NaN.
- `DTYPE = float64` everywhere. `pin_threads(n)` is set before any training, because CPU reruns are bit-exact only
  with threads pinned (MAIS `open-problems/O62/code/protocol.md`, "Pin the BLAS thread count", lines 293–295).
  `pick_device` raises `DeviceUnavailable` for "cuda" without a GPU.
- `setup_logging` runs once per `main()`. Console lines are one plain sentence, without a traceback. `bind_run_id`
  stamps `run=<id>` on every record. `log_to_file` adds a per-run file with full tracebacks. There are no bare
  `print` calls.

## Data contract
- Status files are JSON with `state`, the time, a reason (failed) or file hashes (complete).
- Every data file is mode 0o444.
- Identity files use canonical JSON, so the same object always gives the same bytes.

## Data store
n/a — files on disk. There is no database.

## Load & cost
n/a — no outside calls. `git` runs once per invocation, with a 5 s timeout.

## Security
- **Trust boundaries.** Config files go through one reader (size cap, exact numbers, unknown keys refused). Saved
  runs go through hash verification, and `allow_pickle=False` in the loader. Folder names are checked against a
  safe-name pattern.
- **A hostile input:** an oversized config is refused, an edited result is refused as damaged, and a name with path
  characters is refused.
- **No secrets and no personal data are recorded.**

## Outside-systems contract
n/a — core touches no outside system. `git` is read-only.

## Tests
- **Layer 1** (`test_platform_mechanics.py`): `os.link` refuses an existing name; a flock is released when its holder
  dies; `np.load` without pickle refuses object arrays; `tomllib` keeps decimals exact; generators repeat golden
  draws; float64 is IEEE double.
- **Layer 2:**
  - `test_config_reading.py`: exact decimals; bools, floats, inf and nan refused; the 1 MB cap; unknown keys.
  - `test_seeds.py`: a fixed known integer; label boundaries matter; repeats in a fresh process.
  - `test_run_folder.py`: write-once; read-only; a half-failed write leaves nothing; every legal and illegal status
    move; verification catches an altered file; the lock held and released on kill; unsafe names refused.
  - `test_sweep_folder.py`: records written once then verified; a missing config copy repaired; invocation records
    are new files; output folders are made once.
  - `test_run_identity.py`: the source hash sees edits and renames only to `.py`; git dirty and no-commit; no host or
    user name in the environment; canonical JSON.
  - `test_logging_setup.py`: the run id on every record; a traceback in the file, not on the console; setup twice
    gives no doubled lines.
  - `test_progress.py`.
- **Layer 3:** n/a — core has no flows.
- **Layer 4:** the coin-line smoke and resume tests run every core helper for real (see the experiments doc).
- **Layer 5:** n/a — nothing in core needs a slow check.
- **Layer 6:** n/a — nothing in core is a full run.

## LLM-judge points
n/a — all assertions are deterministic.

## Settings and reproducibility
Core reads no config fields itself. It supplies the reader, the seed derivation, the thread pinning and everything
recorded in a run's identity (see the experiments doc for the full list).

## Checks against theory
n/a — core holds no task or model maths.
