# Phase 5.75 — Recommended Architecture + the Reframing That Is the Real Salvage (Deliverable 10)

> No code, no implementation. Recommendation is **contingent** on the pre-registered probe (`13_…`)
> returning positive residual mechanism MI. Provenance 2026-06-28.

## The reframing IS the salvage (not a new network)
The single most important recommendation is **change the unit of prediction from LABEL to MECHANISM.**

### The arithmetic (why this is the only route past the ceiling)
- Per-LABEL serious-rare is uninferable: ~1,098 serious-rare labels, most with **single-digit train
  positives** (extreme band 1–9, rare 10–49); the test-evaluable tail is ~1–2 positives/label →
  ~7–8/478 labels rankable (Phase 5).
- Pool labels by **mechanism class**. Plausible PK/PD mechanism count is **~20–60** (≈6 major CYPs +
  UGTs + ~5 transporters + ~20–40 PD target/pathway classes). Pooling ~1,098 labels into ~30
  mechanisms gives **~tens of labels and hundreds–thousands of positives per mechanism** — a **1–2
  order-of-magnitude** increase in effective positives *per estimated parameter set*.
- A mechanism expert is therefore **estimable**, where a per-label head was not. Labels are read out
  from mechanisms (a label = a noisy observation of one or more active mechanisms).

→ This converts an **impossible sparse-label task** into a **possibly-tractable pair→mechanism task**.

## Recommended cell (from `04_…`/`07_…`): O2
**External-KG mechanism routing**, drug-intrinsic key, prototype-or-retrieval substrate:
- **Mechanism nodes** from drug-intrinsic enzyme/target/pathway memberships (`05_…`, `09_…`).
- **Router:** multi-source (structure ⊕ enzyme ⊕ target/pathway), top-k sparse, *selective* — outputs
  pair→mechanism relevances (interpretable).
- **Mechanism experts:** pooled over all same-mechanism positives.
- **Clinical observation heads:** read labels from active mechanisms; observation model O≠Y\* retained.
- **Interpretability-first variant (recommended for a Nature-Medicine story):** graph **retrieval**
  (paradigm 3) so every prediction cites its mechanism route.
- **Bias guards (carry from prior phases):** strict drug-disjoint cold; drug-intrinsic-only inputs;
  malignancy/indication flag; bias-leak guard; no pair-level DDI tables.

## Evaluation (the metric must move)
- **Primary:** mechanism-level retrieval (can the model route an unseen pair to its correct PK/PD
  mechanism?) + interpretability (route audited against held-out, audit-only DDI-mechanism tables).
- **Secondary, honest-negative-tolerant:** serious-rare AUPRC under strict cold (expected to remain
  weak; reported as such, never the headline).
- **Conservative anchors:** product-stratified strict splits; small-molecule subset scope.

## Three load-bearing conditions (ALL required — absent any one, do NOT build)
1. **External drug-intrinsic mechanism data** acquired at adequate serious-rare coverage (`09_…`).
2. **Probe positive:** residual mechanism MI excludes 0, biologically coherent (`13_…`).
3. **Mechanism-level evaluation** adopted (not serious-rare AUPRC as the headline).
"Partially salvageable, conditional" must **not** soften into a green light: if any condition fails,
the honest answer is "not salvageable from available data" (verdict E).
