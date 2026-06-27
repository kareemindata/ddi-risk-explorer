# Observation Model — canonical target semantics (Phase 3 / Gate B)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · author hand-authored
> this session. This file defines the NON-NEGOTIABLE semantics every later artifact must use.

## The three quantities

- **O_{ijℓ} ∈ {0,1}** — the *observation*. `O=1` ⇔ drug pair (i, j) has an **observed / co-reported**
  TWOSIDES/FAERS-style signal for label ℓ. This is what `rq5_full_labels.npz` (Y) stores.
- **O_{ijℓ} = 0** — the signal is **unobserved** in the dataset. It does **NOT** mean: no adverse
  event · clinically safe · clinically negative · true negative · causal absence · interaction
  disproven. ~**98.4%** of the matrix is O=0 and is **unobserved**, not confirmed-negative.
- **Y\*_{ijℓ}** — the **true causal clinical adverse-event outcome**. **Latent and unavailable** in
  TWOSIDES/FAERS-style data. We never observe Y\*.
- **s_{ijℓ}** — the model output: a **pharmacovigilance ranking / triage score**, *not* a probability
  of an adverse event, unless calibration + clinical validation prove otherwise.

## What this means for the results (must be stated)

1. **AUPRC is measured against observed-signal labels (O), not against Y\*.** A high or low AUPRC is a
   statement about retrieving **observed co-reports**, not about predicting clinical adverse events.
2. **The serious-rare "noise-floor" central result is a SIGNAL-RANKING result, not clinical outcome
   prediction.** Saying "serious-rare prediction sits at the noise floor on the inductive split" means
   the model cannot reliably **rank observed serious-rare co-reports** for pairs involving unseen
   drugs. It is an even *weaker* claim than predicting clinical events — it is about ordering observed
   pharmacovigilance signals. It must never be read as "the model fails to predict fatal interactions"
   or "these pairs are safe."
3. **Calibration / triage language is restricted accordingly.** `s` may be called a *ranking score*
   or *triage priority*; it may be called a *probability* only inside an explicit calibration analysis
   that has fitted and validated a calibrator. Top-decile "enrichment" describes enrichment for
   **observed** serious-rare co-reports.
4. **Unobserved ≠ safe.** No output may label a pair "safe", "negative", or "no adverse event".
   Absence of an observed signal is **absence of evidence**, driven by reporting coverage/biases.

## Why the matrix is positive-unlabelled (PU)

TWOSIDES/FAERS-style data records **spontaneous reports** that crossed a disproportionality screen.
Non-reporting is pervasive and biased (drug age, market size, indication, stimulated reporting). So
O=0 conflates "truly no interaction" with "not yet reported / below threshold". Treating O=0 as a
confirmed negative (as all current losses do — see `current_target_semantics_audit.md`) is the
standard simplification but is **scientifically a PU assumption**, and its sensitivity must be probed
(`loss_sensitivity_plan.md`).

## Forbidden vs preferred language (enforced by `metric_language_guard.md`)

- **Forbidden:** true negative · safe pair · no adverse event · clinically negative · probability of
  adverse event · confirmed DDI · model predicts clinical causality.
- **Preferred:** unobserved · unlabelled · observed signal · co-reported signal · pharmacovigilance
  signal · weak label · ranking score · observed-vs-unobserved matrix.
