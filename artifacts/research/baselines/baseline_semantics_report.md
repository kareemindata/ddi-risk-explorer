# Baseline Semantics Report (Phase 4C)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · harness
> `scripts/phase4_baselines.py` · results `baseline_results.csv`. **No deep training.** Indicative
> numbers (heavy baselines on reference + 2 stratified + semi-cold; repeated-over-12 is a Phase-5
> minimum). All AP values are **observed-signal** AP (retrieval of co-reports), not clinical outcome.

## The single most important Phase-4 result

**On strict drug-disjoint cold, a trivial drug-popularity baseline carries NO signal — it equals the
no-skill floor.** Because both test drugs are unseen, their *train* report-degree is 0, so the score
is constant. Serious-rare view, reference split A_70_15_15/random/s123:

| baseline | macro-AP | median-AP | frac of serious-rare labels beating own floor | lineage |
|---|---:|---:|---:|---|
| no_skill_floor | 0.000555 | — | — | clean |
| **drug_popularity_train_only** | **0.000555** | 0.000451 | **0.000** | **clean (train-only)** |
| drug_popularity_full_universe_audit | 0.135330 | 0.056641 | 1.000 | **LEAKY (test-inclusive degree)** |
| graph_availability | 0.000675 | 0.000590 | 0.826 | clean (metadata) |

`train_only == floor` (and beats it on **0%** of labels). The leaky full-universe version "scores"
0.135 ONLY by peeking at test report volume — it is audit-only.

## Contrast: semi-cold still has the confound

Serious-rare, semi-cold split:

| baseline | macro-AP | frac beating own floor |
|---|---:|---:|
| no_skill_floor | 0.000102 | — |
| **drug_popularity_train_only** | **0.000811 (≈8× floor)** | **0.923** |
| drug_popularity_full_universe_audit | 0.028136 | 0.984 |

On semi-cold, train-only popularity beats the floor on **92%** of serious-rare labels — because each
test pair has a **seen** partner whose train report-degree carries signal. So semi-cold "performance"
is partly report-volume, not interaction biology.

## Why this matters (O ≠ Y\*, made numeric)

The drug-popularity baseline **quantifies how much serious-rare observed-signal ranking is explained
by report volume rather than biology** — the Phase-3 observation-model concern made concrete.
Consequences:

- **A deep model demonstrates real inductive skill only if it beats the *train-only* popularity
  baseline, not merely the no-skill floor.**
- **Strict cold neutralizes the popularity confound** (train-only popularity = floor) → on strict
  cold, beating the floor IS meaningful. This is a *strength* of the strict benchmark.
- **Semi-cold does not** (popularity = 8× floor) → a strong reason to make strict cold primary.

## Coherence with Phase 3.5
Leaky popularity is higher on strict-random (0.135) than stratified (0.056–0.094) than semi-cold
(0.028) — consistent with the r=0.91 "random reference is the easy end" finding. `graph_availability`
≈ floor (clean null: graph presence alone predicts ~no serious-rare).

## Honesty notes
- Serious-rare macro-AP is a **noisy mean of few-positive APs** (~1–10 positives/label) — median is
  reported alongside (leaky popularity median 0.057 vs mean 0.135), and is consistent with the
  noise-floor thesis, not a contradiction.
- Numbers here are **indicative** (reference + 2 stratified + semi-cold); the Phase-5 minimum is
  **repeated train-only popularity over all 12 strict splits** as the real serious-rare bar.
