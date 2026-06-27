# Repeated Strict-Cold Protocol (Phase 4B)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. The honest headline
> for the strict-cold thesis is the REPEATED aggregate, not any single split.

## Why a single split is insufficient
Across the 12 gate-passing strict splits, `serious_rare_test_evaluable` ranges **137–478** (>3×).
A model evaluated on one split could look strong or weak purely from the split draw. The benchmark
must average over splits.

## Why the selected high-coverage seed may be easier
Selection maximised serious-rare coverage (predeclared, feasibility-based). But coverage correlates
with **test-drug degree at r = 0.91** — higher-coverage splits have more-reported (easier) test
drugs. The reference seed 123 sits on the easy end (test_mean_degree ~46.9k vs ~40k for the harder
stratified splits). So a number from the reference alone is **optimistic**.

## Why repeated mean ± CI is the honest headline
Averaging over the 12 splits with a 95% CI absorbs the split-draw variance and the coverage
confound, and lets superiority be tested (CI must exclude the baseline). The
**product_degree_stratified** splits (harder, product-balanced) are reported as the **conservative
anchor**.

## Why strict cold has fewer retained pairs
A pair is used only if **both** drugs are in the same partition; cross-partition pairs are withheld.
For the reference: **95,981 pairs (45.3%) withheld**, leaving train 107,246 / valid 4,323 / test
4,439. Strict trades coverage for true disjointness.

## Why 478 strict ≠ 771 semi-cold (serious-rare test-evaluable)
Bands are recomputed from the **strict** train set (107k pairs vs semi-cold 119k). Lower per-label
train frequency ⇒ labels shift band ⇒ a **different `serious_rare` label set**, evaluated on a
**different, smaller test set**. The two integers count different things; comparing them is a category
error. (And neither equals the Decagon 964 — Phase 2.5.)

## Operational definition (Phase 5 consumes this)
`strict_cold_config.yaml` → `repeated_evaluation.use = all_gate_passing`, `report = mean ± CI`,
`conservative_anchor = product_degree_stratified`.
