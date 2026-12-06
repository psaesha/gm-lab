# Research log

Predictions are written **before** a run is launched, and observations after, each under a dated heading. Never edit
an earlier entry; add a new dated one instead. A disagreement with a published MAIS value is recorded here before
anything else is done about it. Changing a check's tolerance also needs an entry here first, giving the reason.

---

## 2026-12-06 — Before the atlas-bc check

Commands:

```bash
cd "/home/saesha/TARA Project/gm-lab"
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-named.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-named/<sweep key>
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/atlas-bc.toml
uv run python -m gm_lab.experiments.coin_line.published_checks --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
uv run python -m gm_lab.experiments.coin_line.tables --sweep results/coin_line/sweeps/atlas-bc/<sweep key>
```

### Predictions (write before launch)

### Observations

---

## 2026-12-06 — Before the O8 scan

Commands:

```bash
cd "/home/saesha/TARA Project/gm-lab"
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-8.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-32.toml
uv run python -m gm_lab.experiments.coin_line.estimate --config configs/coin_line/o8-scan-width-128.toml
uv run python -m gm_lab.experiments.coin_line.baseline --config configs/coin_line/o8-scan-width-128.toml
# after each: tables, then published_checks
```

### Predictions (write before launch)

### Observations
