# Strict Cold Split — Denominators (Phase 3.5)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · script
> `scripts/phase3_5_build_strict_cold_split.py`. Counts recomputed from the STRICT split using the
> Phase-2 canonical schema (5-band from STRICT train_freq; serious_rare = derived rare/extreme ∧
> serious severity). Reference materialization A_70_15_15 / random / seed 123.

## ⚠️ NOT like-for-like with semi-cold / Phase-2 numbers

**Bands are recomputed from the STRICT train set (107,246 pairs vs semi-cold 119,810).** Smaller
train ⇒ lower per-label train frequency ⇒ labels slide **common→mid→rare/extreme→absent**. So the
band counts and the derived `serious_rare` set are **different label sets** under different
(train-frequency-defined) bands. **Do not compare 478 to 771, or 1,135 to 1,098, as the same
quantity** — they are not. (See `strict_cold_vs_semicold_comparison.md`.)

## Pairs

| denominator | strict value | semi-cold value | note |
|---|---:|---:|---|
| modeled pairs (universe) | 211,989 | 211,989 | same universe |
| train pairs | 107,246 | 119,810 | strict requires both drugs in train |
| valid pairs | 4,323 | 38,139 | strict valid is drug-disjoint (small) |
| test pairs | **4,439** | 54,040 | strict both-unseen only |
| cross_partition_withheld | **95,981 (45.28%)** | 0 (semi-cold keeps cross pairs) | withheld, counted |
| pct pairs retained | 54.72% | 100% | — |

## Labels (strict train_freq; canonical 5-band)

| band | strict | Phase-2 (semi-cold) | shift |
|---|---:|---:|---|
| common (≥200) | 4,303 | 4,684 | fewer (smaller train) |
| mid (50–199) | 1,909 | 1,967 | — |
| rare (10–49) | 2,398 | 2,363 | — |
| extreme (1–9) | 3,312 | 3,254 | — |
| **absent_untrainable (0)** | **803** | 457 | **more** (labels lost from a smaller train) |

| label denominator | strict value |
|---|---:|
| trainable (train_freq>0) | 11,922 (95.4% of reachable 12,503) |
| test-evaluable (test_freq>0) | 8,586 |
| serious_rare_trainable | 1,135 |
| **serious_rare_test_evaluable** | **478** |
| absent_untrainable | 803 |

## Base rates (observation model)

train base rate (observed positives) 0.01584 · test 0.01836 · **test unobserved rate 0.98164**.
(O=0 is UNOBSERVED, not negative — `weak_labels/observation_model.md`.) Test base rate slightly
exceeds train, consistent with the higher-degree test drugs of this reference seed (see feasibility
report's degree confound).

## Product universe preserved (no deletion)

Non-graph drugs are present in **both** partitions (train 292, test 60) — no product type deleted for
lacking a graph. Full per-drug partition in `strict_cold_drug_partitions.csv`.
