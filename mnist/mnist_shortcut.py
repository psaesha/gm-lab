"""MNIST with a planted shortcut: does rare corrective data fix it, how fast, and does a shortcut-first phase slow it?

The coin line's experiment moved to real images. Exploratory script for the TARA 2026 extension; it is not part of
the checked gm_lab package.

The game
  Every image gets a small white square, the "patch" (4x4 pixels by default), in one of ten fixed places along the
  top and bottom edges, away from the digit. (A 2x2 patch is too faint: SGD learns the digit first and the shortcut
  never leads. At 4x4, shortcut-only training makes every network read the patch within about 8 steps.) Each place
  stands for one digit. In shortcut-only data the patch always shows the true label, so "read the patch" and "read
  the digit" both fit the training data perfectly. In corrective data at fraction eps,
  a share eps of the training images carry a patch that points to a wrong digit (the same images and the same wrong
  digits for every eps, so a smaller eps uses a subset of a larger one's corrective images). The test images always
  carry a wrong patch, so a network that reads the digit and one that reads the patch disagree on every one of them.

  --shortcut background swaps the patch for a louder shortcut spread over the whole image: the digit stays white and
  the background takes one of ten colours (a circle of hues around mid-grey, scaled by --colour-strength), one per
  digit. Images become 3 x 28 x 28, divided by sqrt(3) so a colourless image has the same size as a patch-run image.
  Everything else is unchanged; "patch" in the readouts then means the colour, and clean test images have a black
  background.

What runs
  rarity : one phase at each corrective fraction eps, all the same length. Does the time to switch from the patch
           to the digit scale like 1/eps, as it does on the coin line?
  prefix : a shortcut-only phase of P steps, then the same corrective phase (same eps, same length, same batches).
           Does a longer shortcut-first phase make the fix slower, or leave more networks reading the patch?

Every schedule starts the same networks from the same weights, and every network sees the same batches; the final
phase of every prefix schedule sees exactly the same batches. The networks are one-hidden-layer ReLU MLPs trained
together by stacking their weights, by plain minibatch SGD with a fixed step size, in float32.

Readouts, at each checkpoint and for each network, on a fixed set of conflict test images: the share it labels by
the digit, the share it labels by the patch, and its accuracy on clean test images with no patch. A network's
verdict is "digit" if it follows the digit more often than the patch, "patch" if the reverse, "tie" if equal. The
switch time is the first checkpoint of the final phase after which the verdict stays "digit" to the end, counted
from the start of that phase; it is missing if the network does not end on "digit".

Output: one new folder per invocation, never reused: config.json, one .npz per schedule, summary.json, figures/,
and status.txt ("running", then "complete" or "failed"). A failed run is never read as data.

Run (Colab GPU or laptop CPU; numpy and torch only, MNIST is downloaded on first use):
  python mnist_shortcut.py --smoke                    # seconds: checks everything end to end
  python mnist_shortcut.py --out /content/results     # the default experiment; time it with --smoke first
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import platform
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("mnist_shortcut")

N_CLASSES = 10
IMAGE_SIDE = 28
MNIST_FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", 2051, 60000),
    "train_labels": ("train-labels-idx1-ubyte.gz", 2049, 60000),
    "test_images": ("t10k-images-idx3-ubyte.gz", 2051, 10000),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", 2049, 10000),
}
MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)


# =============================================================================
# Settings
# =============================================================================


@dataclass(frozen=True)
class Phase:
    """One stretch of training at a fixed corrective fraction eps."""

    eps: float
    steps: int


@dataclass(frozen=True)
class Schedule:
    """A named list of phases; the last phase is the one every comparison shares."""

    name: str
    phases: tuple[Phase, ...]


@dataclass(frozen=True)
class Settings:
    """Everything that decides a run. Saved to config.json before training starts."""

    n_networks: int
    hidden: int
    shortcut: str
    patch_side: int
    colour_strength: float
    lr: float
    batch_size: int
    seed: int
    rarity_eps: tuple[float, ...]
    rarity_steps: int
    prefix_steps: tuple[int, ...]
    corrective_eps: float
    corrective_steps: int
    n_probe: int
    eval_every: int
    experiments: tuple[str, ...]
    device: str
    threads: int
    data_dir: str
    out: str
    smoke: bool


def parse_settings(argv: list[str] | None = None) -> Settings:
    """Read the command line into checked, frozen settings (smoke mode shrinks everything to seconds)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-networks", type=int, default=256)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--shortcut", type=str, default="patch", help="patch, or background (a colour per digit)")
    p.add_argument("--patch-side", type=int, default=4, help="patch is side x side white pixels (1 to 4)")
    p.add_argument("--colour-strength", type=float, default=0.5, help="background colour brightness, in (0, 1]")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rarity-eps", type=str, default="0.005,0.01,0.02,0.05,0.1")
    p.add_argument("--rarity-steps", type=int, default=8192)
    p.add_argument("--prefix-steps", type=str, default="0,512,2048,8192,32768")
    p.add_argument("--corrective-eps", type=float, default=0.02)
    p.add_argument("--corrective-steps", type=int, default=8192)
    p.add_argument("--n-probe", type=int, default=2000, help="conflict and clean test images read at each checkpoint")
    p.add_argument("--eval-every", type=int, default=256, help="checkpoint spacing, on top of doubling steps")
    p.add_argument("--experiments", type=str, default="rarity,prefix")
    p.add_argument("--device", type=str, default="auto", help="auto, cpu or cuda")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for torch; 0 keeps torch's default")
    p.add_argument("--data-dir", type=str, default=str(Path.home() / ".cache" / "gm_lab_mnist"))
    p.add_argument("--out", type=str, default="results/mnist")
    p.add_argument("--smoke", action="store_true", help="tiny sizes, seconds on a CPU")
    a = p.parse_args(argv)

    if a.smoke:
        a.n_networks, a.hidden, a.n_probe, a.eval_every = 8, 16, 500, 16
        a.rarity_eps, a.rarity_steps = "0.05,0.2", 96
        a.prefix_steps, a.corrective_eps, a.corrective_steps = "0,48", 0.2, 96
    rarity_eps = tuple(float(x) for x in a.rarity_eps.split(",") if x.strip())
    prefix_steps = tuple(int(x) for x in a.prefix_steps.split(",") if x.strip())
    experiments = tuple(x.strip() for x in a.experiments.split(",") if x.strip())
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    checks = [
        (a.n_networks >= 1, "--n-networks must be at least 1"),
        (a.hidden >= 1, "--hidden must be at least 1"),
        (a.shortcut in ("patch", "background"), "--shortcut must be patch or background"),
        (1 <= a.patch_side <= 4, "--patch-side must lie in [1, 4] (the ten places are 6 pixels apart)"),
        (0 < a.colour_strength <= 1, "--colour-strength must lie in (0, 1]"),
        (a.lr > 0, "--lr must be positive"),
        (a.batch_size >= 1, "--batch-size must be at least 1"),
        (all(0 < e <= 1 for e in rarity_eps), "--rarity-eps values must lie in (0, 1]"),
        (0 < a.corrective_eps <= 1, "--corrective-eps must lie in (0, 1]"),
        (all(s >= 0 for s in prefix_steps), "--prefix-steps must be non-negative"),
        (a.rarity_steps >= 1 and a.corrective_steps >= 1, "phase lengths must be at least 1"),
        (1 <= a.n_probe <= 10000, "--n-probe must lie in [1, 10000]"),
        (a.eval_every >= 1, "--eval-every must be at least 1"),
        (set(experiments) <= {"rarity", "prefix"} and experiments, "--experiments takes rarity and/or prefix"),
        (device in ("cpu", "cuda"), "--device must be auto, cpu or cuda"),
        (device != "cuda" or torch.cuda.is_available(), "--device cuda asked for, but CUDA is not available"),
    ]
    for ok, message in checks:
        if not ok:
            p.error(message)
    return Settings(
        n_networks=a.n_networks,
        hidden=a.hidden,
        shortcut=a.shortcut,
        patch_side=a.patch_side,
        colour_strength=a.colour_strength,
        lr=a.lr,
        batch_size=a.batch_size,
        seed=a.seed,
        rarity_eps=rarity_eps,
        rarity_steps=a.rarity_steps,
        prefix_steps=prefix_steps,
        corrective_eps=a.corrective_eps,
        corrective_steps=a.corrective_steps,
        n_probe=a.n_probe,
        eval_every=a.eval_every,
        experiments=experiments,
        device=device,
        threads=a.threads,
        data_dir=a.data_dir,
        out=a.out,
        smoke=a.smoke,
    )


def build_schedules(s: Settings) -> list[Schedule]:
    """The rarity schedules (one phase per eps) and the prefix schedules (shortcut-only, then the shared fix)."""
    schedules: list[Schedule] = []
    if "rarity" in s.experiments:
        for eps in s.rarity_eps:
            schedules.append(Schedule(f"rarity-eps{eps:g}", (Phase(eps, s.rarity_steps),)))
    if "prefix" in s.experiments:
        fix = Phase(s.corrective_eps, s.corrective_steps)
        for p in s.prefix_steps:
            phases = (fix,) if p == 0 else (Phase(0.0, p), fix)
            schedules.append(Schedule(f"prefix-P{p}-eps{s.corrective_eps:g}", phases))
    return schedules


# =============================================================================
# Data: MNIST, the patch, and the corrective images
# =============================================================================


@dataclass(frozen=True)
class Mnist:
    """MNIST as float32 pixels in [0, 1], shape (N, 28, 28), with int64 labels; plus the raw files' sha256."""

    train_images: torch.Tensor
    train_labels: torch.Tensor
    test_images: torch.Tensor
    test_labels: torch.Tensor
    sha256: dict[str, str]


def load_mnist(data_dir: Path) -> Mnist:
    """Download MNIST's four raw files once (into a folder holding nothing else), check their headers, and read them."""
    data_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    digests: dict[str, str] = {}
    for key, (filename, magic, count) in MNIST_FILES.items():
        path = data_dir / filename
        if not path.exists():
            _download(filename, path)
        raw = path.read_bytes()
        digests[filename] = hashlib.sha256(raw).hexdigest()
        arrays[key] = _parse_idx(gzip.decompress(raw), magic, count, filename)
    return Mnist(
        train_images=torch.from_numpy(arrays["train_images"]).float().div_(255.0),
        train_labels=torch.from_numpy(arrays["train_labels"]).long(),
        test_images=torch.from_numpy(arrays["test_images"]).float().div_(255.0),
        test_labels=torch.from_numpy(arrays["test_labels"]).long(),
        sha256=digests,
    )


def _download(filename: str, path: Path) -> None:
    """Fetch one raw MNIST file from the first mirror that answers; write it under a temporary name, then rename."""
    errors: list[str] = []
    for mirror in MNIST_MIRRORS:
        url = mirror + filename
        try:
            logger.info("downloading %s", url)
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        except OSError as error:
            logger.warning("mirror failed for %s: %s", url, error)
            errors.append(f"{url}: {error}")
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return
    raise RuntimeError(f"could not download {filename}: " + "; ".join(errors))


def _parse_idx(data: bytes, magic: int, count: int, filename: str) -> np.ndarray:
    """Read an IDX file (big-endian header, then uint8 data); refuse anything whose header or size is not MNIST's."""
    found_magic, found_count = int.from_bytes(data[0:4], "big"), int.from_bytes(data[4:8], "big")
    if (found_magic, found_count) != (magic, count):
        raise ValueError(f"{filename}: header {found_magic}/{found_count}, expected {magic}/{count}")
    if magic == 2049:
        body, shape = data[8:], (count,)
    else:
        rows, cols = int.from_bytes(data[8:12], "big"), int.from_bytes(data[12:16], "big")
        if (rows, cols) != (IMAGE_SIDE, IMAGE_SIDE):
            raise ValueError(f"{filename}: images are {rows}x{cols}, expected 28x28")
        body, shape = data[16:], (count, IMAGE_SIDE, IMAGE_SIDE)
    if len(body) != math.prod(shape):
        raise ValueError(f"{filename}: {len(body)} bytes of data, expected {math.prod(shape)}")
    return np.frombuffer(body, dtype=np.uint8).reshape(shape).copy()


def patch_corner(label: int, side: int) -> tuple[int, int]:
    """Top-left pixel of the side-by-side patch standing for `label`: 0-4 along the top edge, 5-9 along the bottom."""
    row = 0 if label < 5 else IMAGE_SIDE - side
    return row, (IMAGE_SIDE - (24 + side)) // 2 + 6 * (label % 5)


def stamp_patches(images: torch.Tensor, patch_labels: torch.Tensor, side: int) -> torch.Tensor:
    """A copy of `images` (N, 28, 28) with a white side-by-side patch at the place standing for each patch label."""
    out = images.clone()
    for label in range(N_CLASSES):
        row, col = patch_corner(label, side)
        chosen = (patch_labels == label).nonzero(as_tuple=True)[0]
        out[chosen, row : row + side, col : col + side] = 1.0
    return out


def wrong_labels(labels: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """For each label, a different label drawn uniformly from the other nine."""
    return (labels + torch.randint(1, N_CLASSES, labels.shape, generator=gen)) % N_CLASSES


@dataclass(frozen=True)
class PatchPlan:
    """Which training images get a misleading patch at each eps (a fixed random order; eps takes the first share)."""

    order: torch.Tensor  # a permutation of the training images
    wrong: torch.Tensor  # the misleading patch label for each training image


def make_patch_plan(train_labels: torch.Tensor, seed: int) -> PatchPlan:
    """Fix, once per run, the order in which images turn corrective and the wrong digit each one would show."""
    gen = torch.Generator().manual_seed(seed * 7919 + 1)
    order = torch.randperm(len(train_labels), generator=gen)
    return PatchPlan(order=order, wrong=wrong_labels(train_labels, gen))


def background_colours() -> torch.Tensor:
    """Ten background colours, one per digit: (10, 3) RGB in [0, 1], evenly spaced on a circle of hues round mid-grey.

    Points on a circle are each separable from the rest by a straight cut, so a linear readout can tell them apart.
    """
    u = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64) / math.sqrt(2)
    v = torch.tensor([1.0, 1.0, -2.0], dtype=torch.float64) / math.sqrt(6)
    angles = torch.arange(N_CLASSES, dtype=torch.float64) * (2 * math.pi / N_CLASSES)
    circle = torch.cos(angles)[:, None] * u + torch.sin(angles)[:, None] * v
    return (0.5 + 0.6 * circle).float()


def paint_backgrounds(images: torch.Tensor, colour_labels: torch.Tensor, strength: float) -> torch.Tensor:
    """White digits (N, 28, 28) on the colour standing for each label, scaled by strength: (N, 3 * 784) / sqrt(3).

    Strength 0 gives the clean version: the digit on black, in three equal channels.
    """
    colours = background_colours()[colour_labels] * strength  # (N, 3)
    ink = images[:, None, :, :]
    painted = ink + (1.0 - ink) * colours[:, :, None, None]
    return painted.reshape(len(images), -1) / math.sqrt(3)


def input_size(s: Settings) -> int:
    """Pixels per flattened input: 784 for the patch, 3 x 784 for the coloured background."""
    return IMAGE_SIDE * IMAGE_SIDE * (1 if s.shortcut == "patch" else 3)


def with_shortcut(images: torch.Tensor, shortcut_labels: torch.Tensor, s: Settings) -> torch.Tensor:
    """Flattened images carrying the shortcut for each given label: the patch, or the background colour."""
    if s.shortcut == "patch":
        return stamp_patches(images, shortcut_labels, s.patch_side).reshape(len(images), -1)
    return paint_backgrounds(images, shortcut_labels, s.colour_strength)


def without_shortcut(images: torch.Tensor, s: Settings) -> torch.Tensor:
    """Flattened clean images in the same input format: no patch, or a black background."""
    if s.shortcut == "patch":
        return images.reshape(len(images), -1)
    return paint_backgrounds(images, torch.zeros(len(images), dtype=torch.long), 0.0)


def training_images(mnist: Mnist, plan: PatchPlan, eps: float, s: Settings) -> torch.Tensor:
    """Training images for one phase, flattened: a misleading shortcut on round(eps * N) of them."""
    n = len(mnist.train_labels)
    shortcut_labels = mnist.train_labels.clone()
    corrective = plan.order[: round(eps * n)]
    shortcut_labels[corrective] = plan.wrong[corrective]
    return with_shortcut(mnist.train_images, shortcut_labels, s)


@dataclass(frozen=True)
class Probe:
    """The fixed test images read at every checkpoint: conflict images (wrong shortcut) and the same images clean."""

    conflict: torch.Tensor  # (n_probe, input size)
    clean: torch.Tensor  # (n_probe, input size)
    digit: torch.Tensor  # (n_probe,) true labels
    patch: torch.Tensor  # (n_probe,) the wrong digit each conflict image's shortcut points to


def make_probe(mnist: Mnist, s: Settings) -> Probe:
    """Pick n_probe test images and give each a shortcut pointing to a wrong digit (fixed by the seed)."""
    gen = torch.Generator().manual_seed(s.seed * 7919 + 2)
    chosen = torch.randperm(len(mnist.test_labels), generator=gen)[: s.n_probe]
    images, digit = mnist.test_images[chosen], mnist.test_labels[chosen]
    patch = wrong_labels(digit, gen)
    return Probe(
        conflict=with_shortcut(images, patch, s).to(s.device),
        clean=without_shortcut(images, s).to(s.device),
        digit=digit.to(s.device),
        patch=patch.to(s.device),
    )


# =============================================================================
# Networks, training, readouts
# =============================================================================


def init_networks(n: int, hidden: int, seed: int, d_in: int) -> list[torch.Tensor]:
    """Starting weights for n one-hidden-layer networks, drawn on the CPU from the seed (so CPU and GPU match)."""
    gen = torch.Generator().manual_seed(seed * 7919 + 3)
    w1 = torch.randn(n, d_in, hidden, generator=gen) / math.sqrt(d_in)
    w2 = torch.randn(n, hidden, N_CLASSES, generator=gen) / math.sqrt(hidden)
    return [w1, torch.zeros(n, 1, hidden), w2, torch.zeros(n, 1, N_CLASSES)]


def forward(params: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Logits of every network on the same inputs: x (B, 784) -> (n_networks, B, 10)."""
    w1, b1, w2, b2 = params
    return torch.relu(x @ w1 + b1) @ w2 + b2


@torch.no_grad()
def read_networks(params: list[torch.Tensor], probe: Probe, chunk: int = 1000) -> dict[str, torch.Tensor]:
    """Per network: share of conflict images labelled by the digit, share labelled by the patch, clean accuracy."""
    goal, patch, clean = [], [], []
    for start in range(0, len(probe.digit), chunk):
        end = start + chunk
        conflict_pred = forward(params, probe.conflict[start:end]).argmax(-1)
        clean_pred = forward(params, probe.clean[start:end]).argmax(-1)
        goal.append((conflict_pred == probe.digit[start:end]).sum(1))
        patch.append((conflict_pred == probe.patch[start:end]).sum(1))
        clean.append((clean_pred == probe.digit[start:end]).sum(1))
    n = len(probe.digit)
    return {
        "goal_share": torch.stack(goal).sum(0).float().div(n).cpu(),
        "patch_share": torch.stack(patch).sum(0).float().div(n).cpu(),
        "clean_acc": torch.stack(clean).sum(0).float().div(n).cpu(),
    }


def checkpoint_steps(schedule: Schedule, eval_every: int) -> list[int]:
    """Steps to read at: 0, 1, 2, 4, ... and every eval_every steps, counted from each phase's start, plus the end."""
    steps: set[int] = set()
    start = 0
    for phase in schedule.phases:
        rel = 1
        steps.add(start)
        while rel < phase.steps:
            steps.add(start + rel)
            rel *= 2
        steps.update(range(start, start + phase.steps, eval_every))
        start += phase.steps
    steps.add(start)
    return sorted(steps)


def phase_batch_generator(seed: int, phases_from_end: int) -> torch.Generator:
    """Batch order for a phase, keyed by its place from the end: every schedule's final phase gets the same batches."""
    return torch.Generator().manual_seed(seed * 7919 + 1000 + phases_from_end)


def train_schedule(
    schedule: Schedule, start: list[torch.Tensor], mnist: Mnist, plan: PatchPlan, probe: Probe, s: Settings
) -> dict[str, np.ndarray]:
    """Train copies of the starting networks through the schedule by SGD, reading them at every checkpoint."""
    params = [p.clone().to(s.device).requires_grad_(True) for p in start]
    labels = mnist.train_labels.to(s.device)
    checkpoints = checkpoint_steps(schedule, s.eval_every)
    wanted = set(checkpoints)
    rows: dict[str, list[torch.Tensor]] = {"goal_share": [], "patch_share": [], "clean_acc": [], "batch_loss": []}
    last_loss = torch.full((s.n_networks,), float("nan"))
    step = 0

    def record() -> None:
        for key, value in read_networks(params, probe).items():
            rows[key].append(value)
        rows["batch_loss"].append(last_loss.clone())

    for index, phase in enumerate(schedule.phases):
        images = training_images(mnist, plan, phase.eps, s).to(s.device)
        gen = phase_batch_generator(s.seed, len(schedule.phases) - 1 - index)
        for _ in range(phase.steps):
            if step in wanted:
                record()
            batch = torch.randint(0, len(labels), (s.batch_size,), generator=gen).to(s.device)
            logits = forward(params, images[batch])
            per_net = (
                F.cross_entropy(logits.reshape(-1, N_CLASSES), labels[batch].repeat(s.n_networks), reduction="none")
                .view(s.n_networks, -1)
                .mean(1)
            )
            per_net.sum().backward()  # summed over networks: each network gets its own, unscaled gradient
            with torch.no_grad():
                for p in params:
                    assert p.grad is not None
                    p -= s.lr * p.grad
                    p.grad = None
            last_loss = per_net.detach().cpu()
            if not torch.isfinite(last_loss).all():
                raise FloatingPointError(f"{schedule.name}: loss is not finite at step {step}")
            step += 1
        del images
    record()
    out = {key: torch.stack(value).numpy() for key, value in rows.items()}
    out["steps"] = np.asarray(checkpoints, dtype=np.int64)
    out["final_phase_start"] = np.asarray(sum(p.steps for p in schedule.phases[:-1]), dtype=np.int64)
    return out


# =============================================================================
# Summaries
# =============================================================================


def verdicts(goal_share: np.ndarray, patch_share: np.ndarray) -> np.ndarray:
    """+1 where a network follows the digit more often than the patch, -1 where the reverse, 0 where equal."""
    return np.sign(goal_share - patch_share).astype(np.int8)


def switch_for_good(steps: np.ndarray, verdict: np.ndarray, phase_start: int) -> np.ndarray:
    """Per network: steps from the final phase's start until the verdict is "digit" for good; NaN if it never is."""
    in_phase = steps >= phase_start
    ok = verdict[in_phase] == 1  # (n_checkpoints_in_phase, n_networks)
    holds_to_end = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)
    first = holds_to_end.argmax(0)
    times = (steps[in_phase][first] - phase_start).astype(float)
    times[~holds_to_end[-1]] = np.nan
    return times


def summarise(schedule: Schedule, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Shares of networks on each side at every checkpoint, and the switch-time quantiles in the final phase."""
    verdict = verdicts(arrays["goal_share"], arrays["patch_share"])
    times = switch_for_good(arrays["steps"], verdict, int(arrays["final_phase_start"]))
    switched = times[~np.isnan(times)]
    quantiles: list[float | None] = (
        [float(q) for q in np.percentile(switched, [25, 50, 75])] if len(switched) else [None, None, None]
    )
    median = quantiles[1]
    return {
        "name": schedule.name,
        "phases": [asdict(p) for p in schedule.phases],
        "final_phase_start": int(arrays["final_phase_start"]),
        "n_networks": int(verdict.shape[1]),
        "switched_for_good": int(len(switched)),
        "switch_time_q25_median_q75": quantiles,
        "eps_times_median_switch": None if median is None else schedule.phases[-1].eps * median,
        "by_checkpoint": [
            {
                "step": int(step),
                "digit_side": int((verdict[i] == 1).sum()),
                "patch_side": int((verdict[i] == -1).sum()),
                "tie": int((verdict[i] == 0).sum()),
                "mean_goal_share": float(arrays["goal_share"][i].mean()),
                "mean_patch_share": float(arrays["patch_share"][i].mean()),
                "mean_clean_acc": float(arrays["clean_acc"][i].mean()),
                "mean_batch_loss": float(np.nanmean(arrays["batch_loss"][i])) if i > 0 else None,
            }
            for i, step in enumerate(arrays["steps"])
        ],
    }


def log_summary(summary: dict[str, Any]) -> None:
    """One plain line per schedule: where the networks ended and how long the switch took."""
    last = summary["by_checkpoint"][-1]
    q = summary["switch_time_q25_median_q75"]
    logger.info(
        "%s: end digit/patch/tie = %d/%d/%d of %d, clean acc %.3f | switched for good %d, q25/median/q75 steps %s",
        summary["name"],
        last["digit_side"],
        last["patch_side"],
        last["tie"],
        summary["n_networks"],
        last["mean_clean_acc"],
        summary["switched_for_good"],
        q,
    )


def save_figures(summaries: list[dict[str, Any]], folder: Path) -> None:
    """Share of networks reading the patch over training, per experiment; and median switch time against eps."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        logger.warning("no figures: matplotlib is not available (%s)", error)
        return
    folder.mkdir()
    for prefix, title, since_fix in (
        ("rarity", "One phase at each eps", False),
        ("prefix", "Shortcut-first, then the same fix", True),
    ):
        chosen = [s for s in summaries if str(s["name"]).startswith(prefix)]
        if not chosen:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for s in chosen:
            rows = s["by_checkpoint"]
            start = int(s["final_phase_start"]) if since_fix else 0
            xs = [r["step"] - start for r in rows if r["step"] - start >= 0]
            ys = [r["patch_side"] / s["n_networks"] for r in rows if r["step"] - start >= 0]
            ax.plot([x + 1 for x in xs], ys, label=str(s["name"]), linewidth=2)
        ax.set_xscale("log")
        ax.set_xlabel("steps since the fix began, plus 1" if since_fix else "training step, plus 1")
        ax.set_ylabel("share of networks reading the patch")
        ax.set_title(title)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / f"{prefix}_patch_share.png", dpi=150)
        plt.close(fig)
    rarity = [s for s in summaries if str(s["name"]).startswith("rarity") and s["switch_time_q25_median_q75"][1]]
    if len(rarity) >= 2:
        eps = np.array([s["phases"][-1]["eps"] for s in rarity])
        med = np.array([s["switch_time_q25_median_q75"][1] for s in rarity])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.loglog(eps, med, "o-", linewidth=2, label="median switch")
        ax.loglog(eps, med[0] * eps[0] / eps, ":", color="grey", label="1/eps through the first point")
        ax.set_xlabel("corrective fraction eps")
        ax.set_ylabel("median steps to switch for good")
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "switch_time_vs_eps.png", dpi=150)
        plt.close(fig)


# =============================================================================
# Run folder and the flow
# =============================================================================


def new_run_folder(out: Path, smoke: bool, shortcut: str) -> Path:
    """Create a fresh, never-reused folder for this run and mark it running."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = out / f"mnist-{shortcut}-{'smoke-' if smoke else ''}{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "status.txt").write_text("running\n")
    return folder


def run_record(s: Settings, schedules: list[Schedule], mnist: Mnist) -> dict[str, object]:
    """What this run is about to do, and on what: settings, schedules, versions, device and the data's checksums."""
    return {
        "settings": asdict(s),
        "schedules": [{"name": sc.name, "phases": [asdict(p) for p in sc.phases]} for sc in schedules],
        "dtype": "float32",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device_name": torch.cuda.get_device_name(0) if s.device == "cuda" else platform.processor() or "cpu",
        "mnist_sha256": mnist.sha256,
        "started_at": datetime.now(UTC).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    """Read settings, make a fresh run folder, train every schedule from the same starts, save, summarise."""
    s = parse_settings(argv)
    if s.threads:
        torch.set_num_threads(s.threads)
    folder = new_run_folder(Path(s.out), s.smoke, s.shortcut)
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s %(levelname)s run={folder.name} %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(folder / "run.log")],
    )
    try:
        # Load MNIST and fix, once, which images turn corrective and the wrong digits their shortcuts show.
        mnist = load_mnist(Path(s.data_dir).expanduser())
        plan = make_patch_plan(mnist.train_labels, s.seed)
        probe = make_probe(mnist, s)

        # Save what is about to run before any training.
        schedules = build_schedules(s)
        (folder / "config.json").write_text(json.dumps(run_record(s, schedules, mnist), indent=2))
        logger.info("device %s, %d networks, %d schedules -> %s", s.device, s.n_networks, len(schedules), folder)

        # Train every schedule from the same starting networks, saving each one's readouts as it finishes.
        start = init_networks(s.n_networks, s.hidden, s.seed, input_size(s))
        summaries: list[dict[str, Any]] = []
        for schedule in schedules:
            began = time.perf_counter()
            arrays = train_schedule(schedule, start, mnist, plan, probe, s)
            np.savez_compressed(folder / f"{schedule.name}.npz", **arrays)  # pyright: ignore[reportArgumentType]
            summary = summarise(schedule, arrays)
            summary["seconds"] = round(time.perf_counter() - began, 1)
            summaries.append(summary)
            log_summary(summary)

        # Write the summary and figures, then mark the run complete.
        (folder / "summary.json").write_text(json.dumps(summaries, indent=2))
        save_figures(summaries, folder / "figures")
        (folder / "status.txt").write_text("complete\n")
        logger.info("complete: %s", folder)
    except BaseException:
        (folder / "status.txt").write_text("failed\n")
        logger.exception("run failed; %s is marked failed and must not be read as data", folder)
        raise


if __name__ == "__main__":
    main()
