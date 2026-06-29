# Phase 6.6 — auxiliary TARGET (PD) supervision: big random-split gains, but confound-driven (not robust)

> Real training. Auxiliary task = predict drug→TARGET membership (DGIdb, 1,218 drugs, 60 genes incl.
> AR/DRD2/EGFR/ABCB1/HRH1). 12 strict splits, arms plain | target_aux | random_aux(shuffled). Raw:
> `target_aux_validation.json`. Provenance 2026-06-29.

## Serious-rare, paired over 12 splits
| comparison | mean Δ | 95% CI | verdict |
|---|---:|---|---|
| target_aux − plain | +0.00288 | [+0.0005, +0.0053] | EXCLUDES 0 — *but see split-type* |
| target_aux − random_aux (mechanism-specificity) | +0.00199 | [−0.0005, +0.0044] | **UNRESOLVED** |

## Split-type breakdown (the decisive view)
| split type | target_aux − plain | target_aux − random_aux |
|---|---:|---:|
| **random** (degree-confounded) | **+0.00554** | +0.00503 |
| **product-stratified** (conservative anchor) | **+0.00022 (≈ 0)** | **−0.00105 (worse than random labels!)** |

## Reading (facts vs interpretation)
- **FACT — the "beats plain" CI is driven entirely by the random splits.** +0.0055 on random vs +0.0002
  on stratified. The overall CI excluding 0 is a split-type-mixing artifact.
- **FACT — not mechanism-specific.** target_aux − random_aux is UNRESOLVED overall, and on the
  conservative stratified splits target_aux is *worse* than SHUFFLED labels (−0.001). On the honest
  test, the mechanism CONTENT does not help beyond the "is-this-drug-labeled" signal.
- **INTERPRETATION — popularity/coverage confound.** DGIdb target coverage ∝ how well-studied a drug
  is (= high degree/popularity). The aux task teaches a degree signal that helps on the
  degree-confounded random splits (Phase-3.5 r=0.91) but vanishes on the degree-balanced stratified
  splits. The large random-split numbers (up to 0.015) are **confounded, not robust mechanism**.

## Contrast with CYP (Phase 6.5)
CYP-aux WAS mechanism-specific (cyp_aux − random_aux CI excluded 0, +0.0012) — a small clean signal.
The broader TARGET set is MORE degree-confounded (coverage bias), so its mechanism-specificity washes
out. More mechanism breadth ≠ cleaner signal when the labels are popularity-biased.

## Honest verdict (so far)
A small, real, **mechanism-specific** signal exists (clearest in CYP), but it is **weak and does not
survive the conservative (degree-balanced) anchor**; the large target-aux gains are
**popularity/coverage-confounded**. Decisive disambiguation running: **degree-control** (Phase 6.7 —
aux predicts degree itself); if it reproduces the random-split gain, the gain is degree, not mechanism.
