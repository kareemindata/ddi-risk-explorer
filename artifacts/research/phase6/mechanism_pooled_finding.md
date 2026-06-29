# Phase 6.3 — mechanism-pooled serious-rare test: pooling works, CYP mechanism does NOT add

> Frozen, no retraining. Real TDC CYP labels (drug-intrinsic, leakage-safe), InChIKey-mapped.
> Target = pooled serious-rare co-report (≥1 over all serious-rare labels) per pair. Scaffold-disjoint,
> both-drugs-unseen. Raw: `mechanism_pooled_test.json`. Provenance 2026-06-29.

## The numbers
| quantity | value |
|---|---|
| annotated drugs (all 5 CYP inhibition labels) | **206** |
| pairs among them | 3,609 |
| **pooled serious-rare positive pairs** | **161 (base rate 4.5%)** — pooling gave power (vs ~1–2/label) |
| shared-CYP-mechanism enrichment for serious-rare | 1.27× (weak) |
| AUROC structure+degree → pooled serious-rare | **0.873** |
| **AUROC CYP-mechanism ONLY → pooled serious-rare** | **0.497 (≈ chance)** |
| AUROC structure+mechanism | 0.870 |
| **Δ (mechanism adds over structure+degree)** | **−0.004, CI [−0.094, +0.087] → UNRESOLVED** |

## Reading (facts vs interpretation)
- **FACT — the pooling reframe is mechanically sound.** Pooling serious-rare labels gave **161
  positive pairs** (a powered target) instead of ~1–2 per label. The Phase-5.75 idea works *as a way
  to get power*.
- **FACT — CYP mechanism alone predicts pooled serious-rare at chance (0.497).** The CYP
  inhibition/substrate features carry **no detectable signal** about serious-rare co-reports.
- **FACT — CYP mechanism adds nothing over structure+degree** (Δ −0.004; CI includes 0; UNRESOLVED on
  the small set, but mechanism-only at chance is the clean number).
- **FACT — the pooled serious-rare signal that DOES exist (0.873) is structure + reporting-popularity
  (degree), not mechanism.** This is the Phase-4 popularity confound reappearing at the pooled level.

## Honest scope / limitations (this is a bounded negative, not a universal one)
1. **CYP is one mechanism (PK) only.** PD mechanisms — shared **target / pathway** (hERG/QT,
   serotonergic, coagulation) — are **untested** (need ChEMBL/Reactome). Several serious-rare DDIs are
   PD, not CYP.
2. **Small annotated set (206 drugs, 161 positives)** → the Δ CI is wide; "UNRESOLVED" is the precise
   verdict for the delta, while mechanism-only ≈ chance is robust.
3. **Substrate data sparse** (3 isoforms, ~470 drugs) → the classic inhibitor+substrate PK-DDI feature
   is under-covered; mostly "both inhibit" (a weak DDI proxy).
4. **Indication confounding:** malignancy = 41% of serious-rare labels (co-reported via shared disease,
   not CYP).

## What this means for the chain
- `structure → mechanism (CYP)`: **WORKS** (Phase 6.2, 0.75 AUROC).
- `CYP mechanism → serious-rare outcome`: **does NOT add beyond structure+popularity** (this test;
  mechanism-only at chance).
- So the break is confirmed at **mechanism → outcome**, and adding the dominant **PK** mechanism (CYP)
  does **not** rescue serious-rare on the annotated subset. The serious-rare co-report signal is
  dominated by **reporting popularity + structure**, not recoverable CYP mechanism.

## Honest verdict
**On the testable (PK/CYP) mechanism and this annotated subset, mechanism knowledge does not add
serious-rare signal beyond structure+popularity — even after pooling solved the power problem.** The
remaining genuinely-untested door is **PD mechanism (drug→target/pathway via ChEMBL/Reactome)**; that
is the only place a positive could still come from. If PD mechanism also fails to add, the conclusion
becomes: serious-rare co-report structure is reporting/indication-dominated, and is not recoverable
from mechanism on this data — the outcome wall, now tested from the mechanism side.
