# Evaluation Semantics Report (Phase 4A)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. Defines the canonical
> metric schema and its enforcement. Schema: `metrics_schema.json`. Audit: `metric_artifact_audit.csv`.

## What every future metric row must carry

The 30-field schema (`metrics_schema.json`) makes each result self-describing. **Required non-null:**
`split_id`, `evaluated_split`, `target_semantics`, `denominator_label_count`, `denominator_pair_count`.
A row missing any of these is invalid (Phase-4 tests enforce this).

## Why each enforcement exists

- **split_id + evaluated_split** — after Phase 3/3.5 there are *seven* distinct evaluation regimes
  (strict random / strict stratified / strict reference / semi-cold / both-unseen subset / warm /
  frequent-balanced). A bare AUPRC is meaningless without naming which one.
- **target_semantics** — the matrix is observed-signal O, 98.4% unobserved; AUPRC measures
  observed-co-report retrieval, not Y\*. The field forces this to travel with the number.
- **denominator_label_count / denominator_pair_count** — Phase 2 showed 12,725 / 10,773 / 1,098 / 771
  were silently mixed. Denominators now ride on every row.

## Legacy audit result

`metric_artifact_audit.csv`: **10 / 10** existing metric artifacts are `legacy_pre_schema` (none
carry the fields). Each is flagged with an **inferred** `evaluated_split` (e.g. `results_cold.json`,
`rq5_full_metrics.json`, `rq5_multiseed_*` → `semi_cold_at_least_one_unseen_pair_disjoint`;
`benchmark_protocol_result.json` → `frequent_balanced_benchmark`). **None is deleted; none is
relabeled strict cold.** Migration: `legacy_metric_migration_plan.md`.

## Hard rules (enforced by tests)

no metric without split_id · no metric without evaluated_split · no metric without target_semantics ·
no metric without denominators · legacy flagged not deleted · old semi-cold never labeled strict cold ·
zeros never "true negative" · scores never "probability" outside calibration.
