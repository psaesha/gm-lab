# gm-lab: does a network learn the goal or the shortcut?

Suppose the goal you intend and a simpler shortcut both fit the training data. Which one does a neural network learn?
And if a few training examples tell the two apart, how long does it take to switch to the goal?

We study this in a toy game where everything can be measured exactly: the **coin line** of
[MAIS-A8](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex),
a research agenda in Lionel Levine's [Math for AI Safety (MAIS)](https://github.com/Math-for-AI-Safety/MAIS)
repository. It is a one-dimensional version of CoinRun (Langosco et al. 2022). There, agents trained with the coin
always at the end of the level learned "run right" instead of "get the coin".

## The game

```
cell:              0   1   2   3   4
most games:        ·   A   ·   ·   C     goal and shortcut both say "step right"
rare games (ε):    ·   ·   C   ·   A     only the goal says "step left"
test:              C   ·   A   ·   ·     the goal says "step left", the shortcut "step right"
```

A is the agent and C the coin. The network sees (1, agent's cell, coin's cell) and outputs one number: above zero
means "step right", below zero "step left". In a share ε of training games the coin is not at the right end. It is
never at cell 0, so the test game is never seen in training. The networks have two layers and are trained with plain
gradient descent, about 1,000 at once, exactly as A8 specifies.

## What we found

**1. Shortcut first, goal later.** Almost every network first learns "always step right", within a few dozen steps.
The rare games then turn it to the goal. Halve ε and the switch takes twice as long.

![Share of networks following the shortcut during training, for several ε and widths](reports/o8-scan/figures/fig2_shortcut_then_goal.png)

**2. Small networks can get stuck for good.** With 8 hidden units, 1–19% of networks never switch; with 32 or 128,
almost none do. To switch, a network needs at least one hidden unit that votes "left" and is active on the rare
games. Early shortcut training switches many of these off, and some networks lose all of them in the first few steps
and never get one back. About 1 unit in 5 ends up voting "left" at any width, so 8 units are often too few and 32
almost always enough.

**3. Training on the shortcut first does not lock it in** (with plain gradient descent). After a long shortcut-only
phase, two-layer networks switch to the goal *sooner*, because their weights have grown. Compared with a fresh start
whose weights are the same size, the shortcut history costs a little (panel b below).

**4. The same two stages appear on MNIST** with a planted shortcut (a patch or a background colour that gives the
label away). A shortcut-only phase leaves a small lasting cost only when it erodes the real feature (panel c).

![Three findings: switch time against ε; the cost of shortcut history; MNIST](reports/tara-report/figures/fig_results.png)

All results are numerical, at the settings tested. The code reproduces A8's exact results and the published MAIS
results it is checked against; every check run so far passes. Details:
- [O8 scan report](reports/o8-scan/report.md) (findings 1 and 2, and the checks);
- [research log](notes/research-log.md) (every experiment's predictions and observations, including finding 2's
  explanation);
- [lock-in](reports/lockin/) and [MNIST](reports/mnist/) figures and numbers;
- [kernel numbers](reports/kernel-quantities/report.md) and the [MAIS #28 check](reports/o90-ntk-check/report.md).

## Try it

```bash
git clone https://github.com/psaesha/gm-lab.git && cd gm-lab
uv sync                       # needs uv and Python 3.13
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/smoke.toml
```

The smoke run takes seconds. Full sweeps, the GPU notebook, the other experiments and how to read the output are in
[docs/running.md](docs/running.md).

## What's where

| Path | What it holds |
|---|---|
| `src/gm_lab/` | the package; its map is [`architecture.md`](architecture.md) |
| `configs/coin_line/` | one file per sweep |
| `reports/` | one folder per analysis: a script that rebuilds its numbers and figures from saved runs, and the outputs |
| `notes/` | the research log, and drafts of comments for the MAIS issue tracker (not posted) |
| `notebooks/`, `docs/` | the Colab GPU notebook; how to run everything |
| `1D/`, `mnist/` | the first prototype (it ran the lock-in experiments), and the MNIST experiment |

## References

**Math for AI Safety (MAIS).** L. Levine, *Math for AI Safety*, 2026, https://github.com/Math-for-AI-Safety/MAIS,
licensed CC BY 4.0. Read at commit
[`8f6a4a6`](https://github.com/Math-for-AI-Safety/MAIS/tree/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7) (26 November
2026), and the issues on 5–10 December 2026. MAIS agendas are AI-written drafts, and its issues are candidate results
that no human has fully verified.
- **MAIS-A8**, the coin line's specification. Claude Fable 5, audited by GPT 5.6 Sol, *A predictive theory of
  out-of-distribution generalization: which of two perfect policies does gradient descent select?*, draft, July 2026
  ([TeX](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/agendas/A8/MAIS-A8.tex)).
  It supplements **MAIS-P1**: L. Levine, *Math for AI Safety: An Invitation for Mathematicians*, 2026
  ([papers/P1](https://github.com/Math-for-AI-Safety/MAIS/tree/main/papers/P1)).
- **Open problems studied**, all posed in A8:
  - [MAIS-O8](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O8.md): which rule wins;
  - [O84](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O84.md): the switch time;
  - [O86](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O86.md): Q(L);
  - [O90](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O90.md): finite width against
    the kernel limit;
  - [O91](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O91.md): a numerical atlas.
- **Published results checked against**: MAIS issues, credited to the people who posted them.
  - [#16](https://github.com/Math-for-AI-Safety/MAIS/issues/16), the linear crossover exponent (26david26);
  - [#19](https://github.com/Math-for-AI-Safety/MAIS/issues/19), a numerical atlas (Robby955);
  - [#25](https://github.com/Math-for-AI-Safety/MAIS/issues/25), the probe never falls at ε = 0 (26david26);
  - [#28](https://github.com/Math-for-AI-Safety/MAIS/issues/28), the ε = 0 limit in the NTK parameterisation, filed
    for O86 and also covering O90's main statement (26david26).

  [#35](https://github.com/Math-for-AI-Safety/MAIS/issues/35) (Robby955) has been read but not used yet. The values
  taken from these issues, each with its source and the date it was read, are in
  [`published.py`](src/gm_lab/tasks/coin_line/published.py).
- **CPU thread pinning** follows MAIS-O62's
  [code protocol](https://github.com/Math-for-AI-Safety/MAIS/blob/8f6a4a6fbbdb636935e6b60e216233e4cf0101c7/open-problems/O62/code/protocol.md).

**Papers and methods.**
- L. Langosco, J. Koch, L. Sharkey, J. Pfau, L. Orseau, D. Krueger. Goal misgeneralization in deep reinforcement
  learning. *ICML* 2022. [arXiv:2105.14111](https://arxiv.org/abs/2105.14111).
- A. Jacot, F. Gabriel, C. Hongler. Neural tangent kernel: convergence and generalization in neural networks.
  *NeurIPS* 2018. [arXiv:1806.07572](https://arxiv.org/abs/1806.07572).
- Y. Cho, L. Saul. Kernel methods for deep learning. *NeurIPS* 2009. Used for the ReLU kernel.
- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. Gradient-based learning applied to document recognition. *Proc. IEEE*
  86(11):2278–2324, 1998. [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791). Used for MNIST.
- E. B. Wilson. Probable inference, the law of succession, and statistical inference. *JASA* 22:209–212, 1927. Used
  for intervals on shares.
- S. Holm. A simple sequentially rejective multiple test procedure. *Scand. J. Statistics* 6(2):65–70, 1979. Used
  for correcting the statistical checks for multiple tests.
- Genz's algorithm for multivariate normal probabilities, as implemented in SciPy. Used for Q(L).
- Fisher's exact test, Spearman correlation and seed-clustered standard errors are also used.
- Software: PyTorch, NumPy, SciPy and matplotlib, at the versions in `uv.lock`.

## License

[MIT](LICENSE). The MAIS material cited above, including the published values the checks use, stays under CC BY 4.0
and belongs to its authors. MNIST is downloaded from its public mirrors on first use and is not part of this repo.
