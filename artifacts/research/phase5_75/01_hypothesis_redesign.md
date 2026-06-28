# Phase 5.75 — Scientific Hypothesis Redesign (Deliverable 1)

> No code. Provenance 2026-06-28.

## Rejected hypothesis (label-to-label transfer)
> "Knowledge flows from **common labels** → **rare labels**." Labels are the transfer backbone.

Falsified as an *implementation* twice (frequency, structure). More importantly it is **biologically
ill-posed**: an observed side effect is an **endpoint**, downstream of everything causal. Sharing
parameters between two endpoints because they are both "rare" or "look similar" has no biological
warrant.

## Corrected causal chain (mechanism inserted; A×B chemistry removed)
```
Drug A (intrinsic: structure, enzyme roles, targets)
Drug B (intrinsic: structure, enzyme roles, targets)
        │
        ▼
  PK/PD MECHANISM of interaction          ← the true latent variable
   • PK: shared CYP/UGT/transporter (competition, inhibition, induction)
   • PD: shared target / pathway (additive, synergistic, antagonistic)
        │
        ▼
  Biological perturbation (exposure ↑/↓ ; pathway over/under-activation)
        │
        ▼
  Clinical manifestation (organ-system event)
        │
        ▼
  OBSERVED side-effect signal  O_ijℓ      ← what TWOSIDES records (reporting-biased)
```
**Knowledge must flow between MECHANISMS, never between labels.** Labels are observations sampled
(noisily, with reporting bias) from the bottom of this chain. Note the corrected diagram replaces the
user's "Chemical Interaction" node with **PK/PD shared-enzyme/target** — the empirically load-bearing
layer (see `00_…`).

## Central research question (everything revolves around this; not AUPRC)
> **Can knowledge routing in DDI prediction be made *mechanism-aware* (route by shared
> enzyme/target/pathway) instead of *frequency-aware* or *structure-aware* — and is that mechanism
> signal even recoverable from the available data?**

## Two hypotheses, separated (they are NOT the same — a frequent reviewer conflation)
- **H_literal:** mechanism routing improves **serious-rare AUPRC under strict drug-disjoint cold**.
  *Prior (honest): likely FALSE on the headline metric* — routing reroutes existing signal; it cannot
  manufacture positives, and the serious-rare ceiling is ~1–2 train positives/label (Phase 5/5.5M).
- **H_vision (the PhD vision):** the *unit of prediction* should be the **mechanism**, not the label;
  a mechanism-routed model predicts **drug-pair → mechanism**, and clinical labels are read out from
  mechanisms. *Prior: salvageable ONLY IF (i) drug-intrinsic mechanism annotations are obtained, (ii)
  a pre-registered recoverability probe shows non-trivial mechanism↔signal mutual information, and
  (iii) evaluation moves to mechanism-level retrieval + interpretability.* All three are load-bearing.

## What changes in the objective
- OUT: "maximise serious-rare AUPRC by transferring from common labels."
- IN: "discover whether shared-mechanism membership organises the observed-signal structure, and if
  so, route knowledge selectively along mechanisms — evaluated by mechanism recovery and
  interpretability, with serious-rare AUPRC retained as a secondary, honest-negative-tolerant metric."
