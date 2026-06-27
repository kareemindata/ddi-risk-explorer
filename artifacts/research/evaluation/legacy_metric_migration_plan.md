# Legacy Metric Migration Plan (Phase 4A)

> Provenance: 2026-06-26. **No old artifact is deleted or silently corrected.** Each legacy metric
> gets a relabeling instruction; strict-cold artifacts stay separate. Audit: `metric_artifact_audit.csv`.

## Principle
Legacy metrics predate the schema. They are **flagged `legacy_pre_schema`**, kept as-is, and on any
future citation must be wrapped with the inferred `evaluated_split` + `target_semantics`. Old
**semi-cold** metrics must **never** be relabeled strict cold.

## Per-artifact instruction (from the audit)

| artifact | inferred evaluated_split | migration instruction |
|---|---|---|
| `metrics/results_cold.json`, `results_ms_cold_*` | semi_cold_at_least_one_unseen_pair_disjoint | cite as "≥1-unseen-drug inductive (Layer-1/2)"; not strict |
| `rq5/rq5_full_metrics.json` (arms A–H) | semi_cold_at_least_one_unseen_pair_disjoint | the 771 serious-rare is **semi-cold bands**; label as such |
| `rq5/rq5_multiseed_*` (3B vs ASL) | semi_cold_at_least_one_unseen_pair_disjoint | transitional semi-cold multiseed; keep as secondary |
| `rq5/rq5_stage3{a,b,c}` | semi_cold_at_least_one_unseen_pair_disjoint | semi-cold stratified heads |
| `reports/benchmark_protocol_result.json` | frequent_balanced_benchmark | Decagon-matched 964 / freq≥500; warm balanced sanity |
| `metrics/results_warm.json`, `rq5_full_metrics_random.json` | warm_transductive | warm/random sanity |
| `metrics/calibration_cold.json`, `product_eval/` | semi_cold_at_least_one_unseen_pair_disjoint | semi-cold calibration/triage |

## Forbidden migrations
- relabeling any of the above as `strict_drug_disjoint_cold`;
- merging the semi-cold 771 with the strict 478;
- citing semi-cold cold numbers as "drug-disjoint / fully cold".

## Status field added on citation (not in the old files)
When a legacy number appears in a future report/figure, attach: `evaluated_split`, `target_semantics`,
`denominator_label_count`, `denominator_pair_count`, and a "legacy_pre_schema" stamp.
