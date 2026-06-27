# Loss / Objective Catalog (Phase 4D)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. Audits implemented
> losses + prepares sensitivity configs. Table: `loss_assumption_table.csv`. Configs:
> `loss_sensitivity_configs.json`. **No deep training.** No loss is clinically correct.

## Implemented (in `src/.../research/losses.py`)
- **BCE / weighted-BCE / focal / ASL / distribution-balanced.** Every one treats the **98.4%
  unobserved entries as negatives** (the `unobserved_zero_treatment` column). ASL is the least-bad
  (asymmetric focusing + clip on confident negatives) but still assumes 0 = negative. weighted-BCE
  is unstable (micro-AP collapse, RQ5 arm F); focal α=0.25 cannot learn rare positives.

## Prepared (config-only, Phase 5)
- **downweighted-unobserved** (negative weight w<1) — the cheapest test of the 0=negative assumption.
- **sampled-unobserved** (k negatives per positive).
- **ranking (observed-positive vs sampled-unobserved)** — aligns with triage; needs enough positives.
- **label-prior-corrected ranking.**
- **PU / nnPU** — scientifically strongest but π≈0 for serious-rare ⇒ unstable; exploratory only.

## Intuition + treatment (full detail in the CSV)
Each entry documents: mathematical intuition, observed-positive treatment, **unobserved-zero
treatment**, whether it assumes confirmed negatives, compatibility with observed-vs-unobserved
semantics, serious-rare sparsity tolerance, expected failure mode, required metrics, compute cost.

## Non-negotiables
- no loss is described as clinically correct;
- every loss states **how it treats unobserved labels** (`unobserved_treatment` field present for all
  — Phase-4 test enforces this);
- **no report calls unobserved labels true negatives**;
- all Phase-5 experiments fully configurable (`loss_sensitivity_configs.json`).
