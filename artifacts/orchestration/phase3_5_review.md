# Phase 3.5 Gate Review — Strict Drug-Disjoint Cold Split

> Provenance: 2026-06-26 · branch `refactor/risk-stratified-progressive-transfer` · parent commit
> `ab51a8e` · script `scripts/phase3_5_build_strict_cold_split.py` · tests 13/13. **No deep training,
> no paper edit, no artifact deleted/overwritten.** Selection PREDECLARED before evaluation.

## Verdict: PASS

A real strict drug-disjoint cold split exists and is viable as the **primary** benchmark —
operationalized as **repeated evaluation over the 12 gate-passing splits** (NOT the single
materialization). Semi-cold demoted to **secondary** (relabelled "≥1-unseen-drug inductive").

## What was built

- Builder with 4 modes (label_blind_random, product_degree_stratified, label_coverage_screened gate,
  repeated_strict_cold_candidates) × 4 ratios (70/15/15, 80/10/10, 75/10/15, 85/5/10) × 3 seeds.
- **12 / 24 candidates pass** the predeclared feasibility gate (all of ratio A & C; B/D fail —
  10%-test → <3,000 test pairs).
- Reference materialization (wiring only): **A_70_15_15 / random / seed 123** — all overlaps 0,
  test 4,439, valid 4,323, train 107,246, withheld 95,981 (45%), trainable 11,922 (95% reachable),
  serious_rare_test_evaluable 478, non-graph in train+test.

## Two honest disclosures (baked into the reports)

1. **Single-split optimism:** serious_rare_test_evaluable ranges **137–478** across gate-passing
   splits → cold CLAIM must be **mean±CI across splits**.
2. **Coverage–difficulty confound:** sr_test_evaluable correlates with test-drug degree **r=0.91**
   → the chosen seed is on the easier end; the harder `product_degree_stratified` splits are the
   conservative anchor.

## Non-comparability caveat (critical)

Bands are recomputed from the **strict** train set (107k vs 119k pairs), so labels shift band.
**478 ≠ 771** and strict serious_rare_trainable **1,135 ≠ Phase-2 1,098** — different label sets,
not a contradiction. (Enforced by test 19: serious_rare recomputed, not copied.)

## Two wins

- **Strict valid is drug-disjoint** → repairs the Phase-3 "86%-seen valid / model-selection
  mismatch" finding.
- **4,439 purpose-built both-unseen test pairs > 3,906** in the old carved subset → better-powered
  genuine inductive eval.

## Files

`scripts/phase3_5_build_strict_cold_split.py`; `tests/test_phase3_5_strict_cold_split.py`;
`artifacts/research/strict_cold_split/`: strict_cold_candidate_splits.csv, strict_cold_canonical_split.csv,
strict_cold_drug_partitions.csv, strict_cold_layer_index.csv, strict_cold_denominator_report.md,
strict_cold_split_integrity_report.md, strict_cold_feasibility_report.md,
strict_cold_vs_semicold_comparison.md, strict_cold_config.yaml, strict_cold_manifest.json. + this
file + status.json. **No existing artifact modified/deleted.**

## Hardest-reviewer notes (top 10)

1. Selection maximised serious_rare coverage → easier split; mitigated by repeated-set headline + r=0.91 disclosure.
2. 45% of pairs withheld — strict trades coverage for disjointness.
3. serious-rare power low on harder splits (137) → per-label AUPRC noisy (noise-floor thesis).
4. `label_blind_random` ignores product balance; stratified is harder — report both.
5. 803 absent_untrainable (vs 457) — smaller train starves more labels.
6. valid 4,323 pairs is small for selection stability.
7. Degree (n_pair_rows) is association-row count, a coarse "reportedness" proxy.
8. Single dataset / single TWOSIDES release — temporal & cross-dataset splits still absent.
9. Strict cold still uses the same observed-signal O (PU) target — not clinical truth.
10. RxNorm-ID for unseen drugs still untrained (noise) — OOV/no-ID ablation still required (Phase 5).

## Gate verdict

**PASS.** Phase 4 may proceed using **strict cold as the primary benchmark, operationalized as
repeated eval over the 12 gate-passing splits** (mean±CI; product-stratified as conservative anchor),
with semi-cold secondary. All forbidden-claim constraints from Phase 3 still apply.
