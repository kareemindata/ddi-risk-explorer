# Smoke Report (Phase 5B) — wiring/stability only, NOT scientific results

> Provenance: 2026-06-26 · harness `scripts/phase5_strict_train.py --mode smoke --epochs 8` (reference
> split, single seed). **Every smoke row is flagged `smoke_only_not_for_claims = true`. Smoke numbers
> are for shape/schema/training-stability ONLY and are not interpreted as evidence.**

## Operational result: PASS

| item | result |
|---|---|
| models trained end-to-end | **M3_asl, M6_asl_no_id, M7_asl_oov_id** (+ baselines M0/M1/M2) |
| models failed | **none** |
| schema validation | **PASS** (all rows carry split_id, evaluated_split, target_semantics, denominator_label_count, denominator_pair_count, model_name, arm_name, metric_name, metric_value) |
| evaluated_split | `strict_drug_disjoint_cold_reference` (correct) |
| smoke_only_not_for_claims | true on all 101 rows |
| runtime | ~87 s / deep model (8 epochs, RTX 3070); two-phase M8/M9 not in smoke |
| memory | within 8 GB (per-batch dense target 4096×12,725 + model) |
| no-ID / OOV-ID variants | **runnable** (M6 `use_id=False`; M7 shared OOV index) — no blockers |

## Blockers
None. Training is stable; no shape errors, no label-index mismatch, no schema errors.

## Safe to start full reference run?
**Yes.** Preflight PASS + smoke PASS (no failures, schema clean). The full reference run (M0–M9,
25 epochs, two-phase M8/M9 with bias-leak guard) is safe to launch. The repeated 12-split job adds
per-split status tracking (`_split_status.json`) + `--resume` + per-model schema-gated checkpointing,
so a crash costs at most one split.

> No smoke metric is reported here as a result, per the runtime-safeguard instruction.
