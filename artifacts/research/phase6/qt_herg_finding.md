# Phase 6.8 — clean QT/hERG mechanism slice: well-powered, decisively NEGATIVE

> The cleanest possible mechanism→outcome test: hERG blockade is THE mechanism of drug-induced QT
> prolongation; two hERG blockers → additive QT risk. TDC hERG labels (655 + 13,445 drugs), InChIKey-
> mapped. Probe (no training), scaffold-disjoint both-unseen. Raw: `qt_herg.json`. Provenance 2026-06-29.

## Power (the pooling worked)
378 hERG-annotated drugs · 21,795 pairs · 16 QT labels · **8,348 QT-positive pairs (base rate 38%)**.
This is NOT underpowered — pooling QT labels gave thousands of positives.

## Result — shared hERG does NOT predict QT co-reports beyond chance
| measure (leak-free) | value |
|---|---|
| both-hERG enrichment for QT co-report | **1.09×** (negligible) |
| AUROC mechanism-only → QT | **0.533** (≈ chance) |
| AUROC structure → QT | 0.515 (≈ chance) |
| mechanism adds over structure | +0.0002, CI [−0.044, +0.044] → **INCLUDES 0** |
| mechanism vs shuffled-hERG control | +0.0013 → INCLUDES 0 (not even mechanism-specific) |
| **AUROC structure + DEGREE → QT** | **0.856** (popularity dominates) |
| mechanism adds over structure+degree | +0.0003 → INCLUDES 0 |

## Reading (facts vs interpretation)
- **FACT — the cleanest mechanism (hERG→QT), well-powered, carries NO signal beyond chance for the
  observed QT co-reports** (enrichment 1.09×; mechanism-only AUROC 0.533; adds nothing over structure
  or structure+degree; no difference vs shuffled). Leak-free measures (enrichment, mech-only) confirm it.
- **FACT — degree/popularity predicts the QT outcome at 0.856.** The observed signal is reporting-driven.
- **INTERPRETATION — the break is at `mechanism → OBSERVED OUTCOME`, not `structure → mechanism`.**
  We proved structure→CYP = 0.75 (6.2); here mechanism→QT-co-report ≈ chance. So mechanism IS
  structure-derivable, but it does NOT organize the observed co-report signal — because that signal is
  dominated by reporting popularity, not by whether the two drugs share the QT mechanism.

## Why this matters (decisive, and consistent)
This is the cleanest test we can run — unambiguous mechanism, thousands of positives — and it is
**clearly negative**. Combined with frequency transfer, molecular transfer, mechanism features,
mechanism pooling, and mechanism auxiliary (CYP+target), the pattern is now robust: **under strict
drug-disjoint cold, the OBSERVED DDI signal is dominated by reporting popularity, and mechanism does
not add beyond it.**

## The honest pivot this points to (NOT the end)
The blocker is **the OUTCOME, not the mechanism idea.** TWOSIDES co-reports are `O` (reporting-biased),
not `Y*` (true events). Even a perfect mechanism cannot predict a reporting-dominated outcome. To test
the mechanism→outcome link fairly needs a **cleaner outcome than spontaneous co-reports** — e.g. an
adjudicated/curated DDI-event set (CredibleMeds QT list, DrugBank/ONC labelled DDI mechanisms used as
*evaluation* not input, or clinical-trial/EHR-confirmed events). That is the next data frontier, and it
is where the mechanism hypothesis could still be vindicated — just not on reporting-biased TWOSIDES `O`.
