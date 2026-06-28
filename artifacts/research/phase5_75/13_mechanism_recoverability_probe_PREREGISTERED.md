# Phase 5.75 — Mechanism-Recoverability Probe (PRE-REGISTERED decisive gate)

> **No code, no run in this phase.** This pre-registers the single test that decides — *scientifically,
> not empirically* — whether mechanism-aware routing is worth building. It answers the strongest attack
> (A1: "the data lacks mechanism signal") before any architecture is written. Provenance 2026-06-28.

## Question
Does **shared drug-intrinsic mechanism membership** carry information about **observed serious-rare
co-report structure**, beyond what molecular structure already provides — measured on TRAIN ONLY?

## Inputs (all leakage-safe)
- Drug-intrinsic annotations (Phase-6 acquisition): each drug → {CYP/UGT roles, transporters, targets,
  pathways}. **No pair-level DDI tables.**
- TRAIN pairs only of a strict drug-disjoint split (no valid/test touched).
- Structural similarity (Tanimoto, already available) as the nuisance variable to residualise.

## Procedure (specified)
1. For each candidate **mechanism m** (e.g. "both CYP3A4 substrate∧≥1 inhibitor", "share target T",
   "share pathway P"), define a binary pair indicator `S_m(i,j)`.
2. Let `Z(i,j)` = 1 if pair has ≥1 observed serious-rare co-report (TRAIN). Compute:
   - **Enrichment** OR/RR of `Z` given `S_m` vs ¬`S_m`, with CI, per mechanism and pooled.
   - **Mutual information** `MI(S ; Z)` where `S` = full shared-mechanism vector.
3. **Structure control (attack A2):** residualise — `MI(S ; Z | Tanimoto-bin)` (conditional MI) or a
   logistic model `Z ~ Tanimoto + S` reporting the **incremental** likelihood-ratio of `S`. Only the
   *residual* mechanism information counts.
4. **Indication control (attack A5):** repeat excluding malignancy-group labels; report separately.
5. **Power/coverage:** report fraction of serious-rare TRAIN positives whose drugs are annotated; the
   probe is only valid on the annotated core.

## PRE-REGISTERED decision rule (fixed before seeing results)
| outcome | verdict | action |
|---|---|---|
| Residual `MI(S;Z\|struct)` CI **includes 0** AND pooled enrichment OR CI includes 1 | **H_vision DEAD — proven** | STOP. Mechanism routing cannot help; report the information-theoretic negative as the scientific result. No third training run. |
| Residual MI CI **excludes 0**, enrichment OR>1, top mechanisms **biologically coherent** (PK/PD, not artefacts) | **routing has something to route** | PROCEED to O2 architecture (`10_…`), gated, mechanism-level evaluation |
| Signal present but only via indication-confounded labels | **partial / confounded** | proceed only with causal de-confounding (O3); treat as high-risk |
| Annotation coverage of serious-rare positives < a pre-set threshold (e.g. <40%) | **not testable (E)** | report data limitation; do not over-interpret |

## Why this is the right gate
- It converts "maybe the data lacks mechanism" from an opinion into a **measured quantity**.
- It uses **train-only, drug-intrinsic** inputs → no test leakage, no answer-key leakage.
- A null result **kills the hypothesis honestly** (the user asked: if not salvageable, *prove it
  scientifically* — this is the proof), saving a third doomed training run.
- A positive result is the **only** condition under which building O2 is scientifically justified.
