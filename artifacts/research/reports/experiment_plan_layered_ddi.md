# Experiment Plan — Layered DDI / Adverse-Event Framework

All runs use `scripts/run_layered_experiment.py` and `configs/layered_ddi.yaml`. Every arm is
evaluated **per layer**, on **both** the cold (unseen-drug) and warm (random) splits, **multi-seed**
(mean ± std). Weak and failed layers are reported with their gap to target — never hidden, never
seed-cherry-picked. The target gate is **AP-based**; AUROC is secondary context only.

## Ablation arms

| Arm | Layered heads | Transfer (common→rare) | Per-layer tuned loss | Graph adaptation | Purpose |
|---|:--:|:--:|:--:|:--:|---|
| **A** | – (single head) | – | – | – | current baseline (one head over all labels, ASL) |
| **B** | ✓ | – | – (uniform ASL) | – | layered heads, no transfer |
| **C** | ✓ | ✓ | – (uniform ASL) | – | + transfer / shared-prior warm-start |
| **D** | ✓ | ✓ | ✓ (asl/focal + weights) | – | + per-layer loss tuning |
| **E** | ✓ | ✓ | ✓ | ✓ (proxy) | + unfrozen-GINE **proxy** (trainable graph embeddings) |
| **F** | ✓ | ✓ | ✓ | ✓ | best honest configuration |

**On arm E (honesty note).** True end-to-end GINE fine-tuning requires the raw molecular graphs and
the encoder in the training loop. The committed pipeline carries the **pre-computed frozen GINE
embeddings**, so arm E implements an honest **proxy**: the per-drug graph embedding is made a
trainable parameter (initialised from the frozen GINE output) and adapted by back-prop. This tests
whether *adapting the graph representation* helps; it is labelled a proxy, not full encoder
fine-tuning, which is a separate larger run.

## Commands

```bash
# 0) (re)build the label→layer mapping
python -m src.ddi_risk_explorer.research.label_layers

# 1) fast end-to-end smoke (1 seed, tiny epochs, subsampled) — verifies the pipeline
python scripts/run_layered_experiment.py --quick --arms B,C --splits cold

# 2) the real multi-seed ablation (A..F, 3 seeds, both splits)
python scripts/run_layered_experiment.py --arms A,B,C,D,E,F --seeds 42,123,456 --splits cold,warm

# 3) a single arm / split (e.g. the best config on cold)
python scripts/run_layered_experiment.py --arms F --seeds 42,123,456 --splits cold
```

Run with `.venv/Scripts/python.exe` on this machine.

## Expected output files (`artifacts/research/layered/`)

- `<arm>_<split>_seed<seed>.json` — per run: per-layer metrics + the target gate result.
- `layered_results_raw.csv` — one row per (arm, split, seed, layer).
- `layered_results.csv` — aggregated **mean ± std** across seeds per (arm, split, layer).
- `target_gate.md` — PASS/FAIL per (arm, split, layer) on the AP gate, with raw AP and (context) AUROC.
- `layered_summary.json` — run manifest (arms, seeds, splits, layer sizes, targets).
- plus `artifacts/research/rq5/label_layers.csv` · `label_layer_summary.json` · `label_layer_counts.md`.

## Metrics (per layer)

Primary (imbalance-aware): **micro-AP, macro-AP, Recall@15, Precision@15, recall@precision≥0.5,
n_labels, n_positives, coverage, layer_success_score** (= harmonic mean of micro-AP & Recall@15, raw
AP always shown). Secondary (context only): micro/macro **AUROC** — never allowed to pass the gate.

## Honest expectation per layer (the warning, up front)

| Layer | Cold ≥ 0.80 (AP)? | Warm ≥ 0.96 (AP)? |
|---|---|---|
| common | unlikely but closest | unlikely (warm micro-AP ≈ 0.70 today) |
| mid | unlikely | unlikely |
| rare | **very unlikely** (noise floor on cold) | unlikely |
| serious_rare | **very unlikely** (≈0.002 AP on cold today) | unlikely |

The targets are AUROC-scale numbers; **AP on rare/serious-rare labels does not reach them for any
method on this problem** (see `metrics_targets_reality.md`). The framework's contribution is the
**decomposition + transfer + honest per-layer evaluation**, and *measuring exactly how far each layer
is from the target* — not forcing the numbers. If a layer fails, the report says so and by how much.

## Success criteria (what "done well" means here, honestly)

1. Layered arms (B–F) **beat the single-head baseline (A) per layer** on micro-AP for rare /
   serious_rare, multi-seed, CI-aware.
2. Transfer (C > B) and per-layer loss tuning (D > C) show measurable, seed-stable per-layer gains.
3. The warm/cold contrast and each layer's **gap to target** are reported transparently.
4. No arm claims the 0.80/0.96 target via AUROC.
