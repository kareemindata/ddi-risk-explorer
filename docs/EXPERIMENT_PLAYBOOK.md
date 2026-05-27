# Experiment playbook — research-grade runs

This document lists every long-running experiment in the repo, with the
**exact command**, the **artifact it produces**, and the **expected
runtime on an RTX 3070 with 32 GB RAM**. Use it as a launch checklist.

The order below is the suggested order to lift the project from
*conference-tier* (current v1.0 artefacts) to *journal-tier*. Each block
is independent of the next — you can launch any subset.

All commands are run from the repo root with the project venv active.

---

## 0. Sanity check (~30 sec)

```bash
python scripts/smoke_test.py
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

---

## 1. Calibration analysis (no retraining, ~2 min total)

Runs forward passes only against the **existing** warm / cold checkpoints.

```bash
python scripts/analyze_calibration.py --split warm
python scripts/analyze_calibration.py --split cold --checkpoint artifacts/checkpoints/model_cold.pt
```

Outputs:
- `artifacts/metrics/calibration_warm.json`, `calibration_cold.json`
  (ECE pre/post temperature scaling + per-bin counts)
- `artifacts/figures/calibration_reliability_warm.png`,
  `calibration_reliability_cold.png` (reliability diagrams)

---

## 2. Multi-seed runs (warm + cold, ~3.5 hours)

Five seeds give mean +/- std on the headline metrics.

```bash
python scripts/run_multi_seed.py --split warm --seeds 42 123 456 789 1000
python scripts/run_multi_seed.py --split cold --seeds 42 123 456 789 1000
```

Per run: ~17-25 min on RTX 3070 (warm), ~12-18 min (cold).
Total: ~3-3.5 hours.

Outputs:
- `artifacts/multiseed/warm/seed_{seed}/results.json`
- `artifacts/multiseed/warm/summary.json` (mean / std / min / max for top-1,
  top-3, macro-F1)
- Same under `multiseed/cold/`.

Aggregator-only (re-build summary from existing per-seed JSONs):

```bash
python scripts/run_multi_seed.py --split warm --aggregate-only
```

---

## 3. Ablation suite (~3 hours total)

Eight variants, each a separate ~20 min training run on the warm split:

| variant | what's swapped |
|---|---|
| A | baseline (co-attention, multi readout, edges on, 4 layers) |
| B | head = concat (vs co-attention) |
| C | use_edge_features = False (GINE -> GIN) |
| D | readout = mean (vs mean+max+sum) |
| E | readout = set2set |
| F | num_layers = 2 |
| G | num_layers = 6 |
| H | class-weighted CE |

```bash
python scripts/run_ablations.py
# or a subset
python scripts/run_ablations.py --variants A B C D E
```

Outputs:
- `artifacts/ablations/{A..H}/results.json`
- `artifacts/ablations/summary.json`
- `artifacts/figures/ablation_bar.png` (top-1 + macro-F1 per variant)

---

## 4. Curated clinical SE vocabulary (Layer 2 lift, ~10-15 min)

Replaces the statistical frequency-threshold sweep with a manually curated
~50-label vocabulary of clinically watched ADRs (bleeding, QTc prolongation,
hypotension, renal failure, hepatotoxicity, ...). The 0.95 AUROC bar is
realistic on this scope.

```bash
python scripts/train_twosides_curated.py --epochs 40
```

Outputs:
- `artifacts/checkpoints/twosides_head_th-1.pt`
- `artifacts/metrics/twosides_th-1.json`

---

## 5. Attention attribution dump (no retraining, ~30 sec)

Saves raw co-attention matrices for visualization + future substructure-
overlap analysis.

```bash
python scripts/dump_attention.py
```

Outputs (per drug pair):
- `artifacts/attention/{A}_x_{B}/scores.npy`, `alpha_a_to_b.npy`,
  `alpha_b_to_a.npy`, `atoms_a.json`, `atoms_b.json`, `top_pairs.json`,
  `heatmap.png`

---

## 6. Regenerate figures after any of the above

```bash
python scripts/make_readme_figures.py     # Layer 1 plots from latest results.json
python scripts/make_twosides_figures.py   # Layer 2 plots from latest sweep
python scripts/make_explainer_figures.py  # molecular graph + 6-drug network
```

---

## Suggested launch order (one operator, single GPU)

```
1. analyze_calibration.py  (fast — get the calibration story first)
2. dump_attention.py       (fast — get the qualitative attention figures)
3. train_twosides_curated.py (~15 min)
4. run_ablations.py        (overnight, ~3 hours)
5. run_multi_seed.py       (overnight or weekend, ~3-3.5 hours per split)
```

After all of this, the journal paper has: confidence intervals,
ablations isolating every design choice, calibration analysis, a
clinically meaningful Layer 2 result, and quantitative attention
artefacts ready for substructure-overlap analysis.

---

## Hardware notes

- All commands target a **single CUDA device**. The trainers fall back to
  CPU automatically if `torch.cuda.is_available()` is False.
- Batch sizes default to 256 (training) / 512 (eval) — both fit in 8 GB
  VRAM. Raise via `--batch-size 384` if you have headroom.
- `num_workers` defaults to 0 (single-process loading) so SMILES caching
  is shared in-process. Increase only after profiling — molecular-graph
  parsing is not the bottleneck once the cache warms up.
