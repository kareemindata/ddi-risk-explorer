# Baseline Implementation Plan (Phase 4C)

> Provenance: 2026-06-26. What is RUN now (lightweight) vs PLANNED for Phase 5. No deep training.

## Run now (in `baseline_results.csv`)
- **no_skill_floor** (macro/micro-AP) on **all 12 strict gate-passing splits** + semi-cold, per view
  (overall / common / serious_rare) → the repeated floor with mean±CI (`_repeated_floor.json`).
- **drug_popularity_train_only** (clean), **drug_popularity_full_universe_audit** (leaky),
  **graph_availability** on the **reference strict** + **2 product-stratified strict** + **semi-cold**
  splits, per view, with macro-AP and (serious-rare) median-AP + fraction-beating-own-floor.

## Planned for Phase 5 (cheap, not yet run)
- **Repeated train-only drug-popularity over all 12 strict splits** (mean±CI) — this is the real
  serious-rare bar; deferred only because the per-label AP loop is ~20 min, not "lightweight".
- **product-type-prior** baseline (train product-type-pair prevalence) — cheap groupby.
- **PRR/ROR/IC025-only** evidence baseline (from `is_signal`/RQ6) — audit-only/leaky; circularity
  caveat.
- **name/category-only** linear baseline (tiny fit, not deep).
- **nearest-neighbor** (drug-similarity kNN) — needs a similarity index; cold drugs have no train
  neighbors → expected near-floor; implement as a stress test.

## Compatibility
All baselines are compatible with `target_semantics = observed_signal_vs_unobserved` and every strict
/ semi-cold split family. Each emits the full Phase-4A schema (incl. `split_id`, `evaluated_split`,
`denominator_*`, `target_semantics`).

## Hard rule
A deep model "wins" on serious-rare only if it beats **train-only drug-popularity** (repeated,
mean±CI) — beating the no-skill floor alone is **not** sufficient (`baseline_semantics_report.md`).
