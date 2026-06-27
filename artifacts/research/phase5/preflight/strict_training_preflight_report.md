# Strict Training Preflight Report (Phase 5A)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · harness
> `scripts/phase5_strict_train.py --mode preflight`. Manifest: `preflight_manifest.json`.

## Verdict: PASS — real sweeps authorized.

| check | result |
|---|---|
| device | CUDA (RTX 3070) |
| strict split consumed by loader | yes (drug partitions → pair split) |
| train / valid / test pairs materialize | 107,246 / 4,323 / 4,439 |
| **train∩test drug overlap** | **0** (strict drug-disjoint) |
| bands from TRAIN frequency only | yes (`Y[train].sum(0)`) |
| uses strict_cold_layer_index | yes |
| trainable labels (strict train_freq>0) | 11,922 |
| serious_rare_test_evaluable | 478 (>0) |
| test read during training / early stopping | **no** |
| metric schema fields present | yes (split_id, evaluated_split, target_semantics, denominators) |
| target_semantics | observed_signal_vs_unobserved |

All 10 preflight tasks pass: the loader consumes the strict split; train/valid/test matrices
materialize disjointly; the strict (not semi-cold) layer index drives bands; train frequencies alone
set bands / loss weights / heads; validation uses strict valid drugs; test is never read in training
or early stopping; outputs conform to the Phase-4 schema with `evaluated_split =
strict_drug_disjoint_cold_reference`; unobserved entries are documented as UNOBSERVED, never true
negatives. Schema smoke: `strict_metric_schema_smoke.csv`.
