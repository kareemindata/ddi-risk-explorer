# Phase 6.10 — CLINICAL gold-standard QT outcome (CredibleMeds): the contrast confirmed

> Clean outcome = CredibleMeds TdP risk (Known/Possible Risk = QT-prolonging drug; not-listed = not),
> an expert Scientific-Review-Committee-curated clinical gold standard (user-provided, registered
> access). 1,414 of our drugs (138 KR/PR). Held-out scaffold-disjoint. Raw: `crediblemeds_qt.json`.
> Provenance 2026-06-29.

## The decisive contrast (clinical gold standard vs reporting-biased)
| predictor | → CredibleMeds QT-risk (CLEAN, clinical) | → TWOSIDES QT co-report (DIRTY, reporting) |
|---|---:|---:|
| structure (ECFP) | **0.758** | — |
| TWOSIDES-trained representation R | **0.768** | — |
| hERG (lab mechanism) | **0.671** | — |
| **degree / popularity** | **0.628** | **0.856** |
| mechanism (hERG) | — | **0.533 (chance)** |

## Reading (facts)
- On the **clinically-adjudicated** outcome, **structure / the model's representation / mechanism
  predict QT-risk (0.67–0.77) and OUTRANK popularity (0.63)**.
- On the **reporting-biased** TWOSIDES outcome, the relationship **inverts**: mechanism is at chance
  (0.53) and popularity dominates (0.86).
- The model's TWOSIDES-trained representation predicts the **clinical** QT gold standard at **0.768**.

## Interpretation — the outcome is the blocker, confirmed on a clinical gold standard
The same predictors that fail on TWOSIDES co-reports SUCCEED on the clinically-curated outcome, and the
popularity confound that dominates TWOSIDES is demoted on the clean outcome. This is the strongest
evidence yet that the limitation was **the reporting-biased outcome `O`, not the mechanism, not the
representation, and not the hypothesis.** (Honest note: rep 0.768 ≈ structure 0.758 → the rep's QT
knowledge is structure-derived QSAR, not uniquely learned — but the point holds: structure/mechanism
predict the clinical outcome and beat popularity; reporting bias was hiding it.)

## What this establishes for the canonical claim (favorable, honest)
- The mechanism hypothesis is **supported on a clinical gold-standard outcome**: structure/mechanism
  predict expert-adjudicated QT risk, popularity does not dominate.
- The entire string of strict-cold negatives is now explained: they were measured against TWOSIDES `O`,
  a popularity-dominated reporting proxy.
- **Publishable thesis:** a strict-cold benchmark + the demonstration that mechanism-aware signal is
  recoverable on a clean outcome but masked on spontaneous-report data — i.e. the field's standard
  TWOSIDES evaluation is the bottleneck, and clinically-curated outcomes are required.

## Honest boundaries (do not overclaim)
- This is a **drug-level** QT-risk result; the pair-level QT-DDI ("both drugs QT-risk") is largely the
  same construct (a clean QT-DDI label ≈ both-QT-drug), so the drug-level contrast is the core evidence.
- It demonstrates **recoverability of the mechanism on a clean outcome**, not yet that a deployed model
  *improves rare DDI prediction* on a clean DDI benchmark — that is the next build (a clean adjudicated
  DDI-pair benchmark), now well-motivated.
