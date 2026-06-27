# Baseline Catalog (Phase 4C)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · harness
> `scripts/phase4_baselines.py`. **No deep training.** Results: `baseline_results.csv`. Numbers
> summary: `repeated_strict_cold_baseline_summary.md`. Semantics: `baseline_semantics_report.md`.

| baseline | inputs | uses target info? | lineage | clean predictive vs evidence/prior | run now? | expected failure mode |
|---|---|---|---|---|:--:|---|
| **A random / no_skill_floor** | none (constant) | no | n/a | clean (floor) | **run (all 12 strict + semicold)** | AP ≈ base rate by construction |
| **B label prevalence** | train label freq | train-only | train | clean predictive (prior) | run (= floor macro; micro ranks by prevalence) | only ranks labels, not pairs |
| **C train-label-prior** | train label freq | train-only | train | clean prior | = B | same |
| **D drug popularity (train-only)** | per-split TRAIN drug degree | train-only | **train (clean)** | clean predictive | **run (reference + stratified + semicold)** | strict cold: unseen drugs → 0 train degree → collapses to floor |
| D' drug popularity (full-universe) | full-universe degree (test-inclusive) | **YES (leaky)** | full-universe | **evidence/AUDIT-only (leaky)** | run, **flagged leaky** | inflates via test report volume |
| **E product-type prior** | product-type-pair train prevalence | train-only | train | clean prior | plan (Phase 5, cheap) | coarse; ignores identity |
| **F graph-availability** | has_graph1 & has_graph2 | no | metadata | clean representation flag | **run** | ≈ floor (graph presence predicts ~nothing) |
| G name/category-only | name tokens + category | train-only | train | clean predictive | plan (needs a tiny linear fit) | weak; lexical only |
| H PRR/ROR/IC025-only | disproportionality over all pairs | **YES (test-inclusive)** | full-universe | **evidence baseline, audit-only (leaky)** | plan (artifacts exist: is_signal) | circular vs observed signal |
| I nearest-neighbor | drug-drug similarity | train-only | train | clean predictive | **plan** (needs similarity index) | cost; cold drugs have no neighbors |

## Non-negotiables
- every future deep model must beat **label-prevalence** AND the **train-only drug-popularity**
  baseline (D), not merely the no-skill floor;
- every deep model compared against ≥1 domain/pharmacovigilance baseline (H, evidence/audit-only);
- any outcome/test-derived baseline (D', H) is labelled **evidence/prior/audit-only**, never a clean
  predictive baseline; none may score a model with test outcomes unless marked invalid/leaky.
