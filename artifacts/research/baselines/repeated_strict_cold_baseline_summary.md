# Repeated Strict-Cold Baseline Summary (Phase 4C)

> Provenance: 2026-06-26 · harness `scripts/phase4_baselines.py` · `_repeated_floor.json`,
> `baseline_results.csv`. **No deep training.** Observed-signal AP (not clinical outcome).

## No-skill floor — mean ± 95% CI over the 12 gate-passing strict splits

| view | macro-AP floor (mean) | 95% CI |
|---|---:|---|
| overall | 0.02494 | [0.02422, 0.02565] |
| common | 0.04166 | [0.03786, 0.04547] |
| **serious_rare** | **0.000352** | [0.000300, 0.000404] |

This is the floor a random / label-prevalence baseline achieves. **Every future deep model must
exceed it (with mean±CI across the 12 splits) to claim any skill.**

## The real serious-rare bar = train-only drug-popularity (not the floor)

On strict cold, **train-only popularity = the floor** (it has no signal: unseen test drugs have 0
train report-degree). So on strict cold, beating the floor is *equivalent to* beating popularity —
the confound is neutralized. (Indicative per-split values: train-only popularity macro-AP equals each
split's floor exactly, e.g. 0.000555 on the reference; full reproduction in `baseline_results.csv`.)

> On **semi-cold** the bar is higher: train-only popularity ≈ **8× the floor** (the seen partner
> leaks report volume) — another reason strict cold is the honest primary benchmark.

## What this establishes for Phase 5
1. Headline strict-cold results = **mean ± CI over the 12 splits**, vs the floor (and, when run
   repeated, vs train-only popularity).
2. **Beating the no-skill floor on strict cold is meaningful** (popularity confound neutralized) —
   unlike semi-cold.
3. Phase-5 minimum baseline: **repeated train-only drug-popularity over all 12 strict splits**
   (mean±CI) as the serious-rare bar; plus product-type-prior and the audit-only PRR/IC evidence
   baseline.

## Forbidden readings
- "drug-popularity gets 0.135 on serious-rare" — that is the **leaky** full-universe number
  (test-inclusive degree), audit-only; not a predictive bar.
- comparing these strict serious-rare AP values to the semi-cold 771-denominator numbers (different
  bands / label sets).
