# Strict Data-Loader Audit (Phase 5A)

> Provenance: 2026-06-26 · harness `scripts/phase5_strict_train.py` (class `Ctx`). No deep training
> in this audit.

## What the loader does
- **Pairs / target:** `rq5_full_pairs_dataset.csv` + `rq5_full_labels.npz` (binarised observed-signal
  matrix O, zeros = UNOBSERVED).
- **Strict split:** drug → partition from `strict_cold_split/strict_cold_drug_partitions.csv`
  (reference) or regenerated per (ratio, mode, seed) via `phase3_5_build_strict_cold_split.partition_drugs`
  (repeated). A pair joins split `s` iff **both** drugs ∈ partition `s`; cross-partition pairs are
  excluded (never train/valid/test).
- **Features:** `build_drug_feature_tensors` (frozen GINE graph + RxNorm-id + name EmbeddingBag +
  category + modality flags) — unchanged from the main pipeline.
- **Bands:** recomputed **per split** from `Y[train_rows].sum(0)` (TRAIN only) with the canonical
  5-band function; serious_rare = band∈{rare,extreme} ∧ severity∈{serious,severe,fatal}
  (`severity_heuristic` from `strict_cold_layer_index.csv`).

## Leakage guards (verified)
- bands / loss weights / head construction / label priors use **train frequency only**;
- validation loss uses **strict valid drugs only**;
- **test is never read** during training or early stopping (early stopping on valid loss);
- held-out (valid/test) drug RxNorm-ids are untrained (no-ID and OOV-ID ablations available:
  `use_id=False` / shared OOV index).

## ID-ablation wiring
- **M6 no-ID:** `MultiModalDrugModel(use_id=False)` — drops the id embedding entirely.
- **M7 OOV-ID:** every non-train-partition drug row → a single shared OOV index (`n_drugs`), embedding
  table `n_drugs+1`. Train drugs keep their identity; unseen drugs share one consistent OOV vector.

## Schema conformance
Every emitted row carries the 30-field Phase-4 schema, `evaluated_split ∈
{strict_drug_disjoint_cold_reference, strict_drug_disjoint_cold_random,
strict_drug_disjoint_cold_product_stratified}`, `target_semantics = observed_signal_vs_unobserved`.
