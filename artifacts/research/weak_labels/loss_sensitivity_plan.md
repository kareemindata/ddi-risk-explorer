# Loss Sensitivity Plan — unobserved-entry treatment (Phase 3 / Gate B)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · author hand-authored.
> **Design only — NO training run here.** Hooks/config in `pu_sensitivity_config.json`. The goal is to
> probe how much the serious-rare ranking result depends on the "unobserved = negative" assumption.

Each mode states explicitly **how O=0 entries are treated**. All modes keep observed positives (O=1)
as positives and never invent confirmed negatives.

| mode | O=0 treated as | objective (sketch) | key assumption | failure modes | compatible models | compute | metrics required |
|---|---|---|---|---|---|---|---|
| **A. baseline (current)** | full negative | BCE/ASL over all 0/1 | unobserved = negative | over-penalises true-but-unreported positives; optimistic AUPRC vs Y\* | all | reference (already run) | AP/band, ECE — with `target_semantics` |
| **B. downweighted-unobserved** | negative with weight w<1 | BCE/ASL with per-negative weight `w` (or ASL `clip` swept) | unreported ≈ partially-missing | w too small ⇒ collapse to all-positive; needs tuning | all (loss-side only) | 1x train per w (deferred) | same + sweep over w |
| **C. sampled-unobserved (neg sampling)** | a sampled subset as negatives | per step sample k·#pos negatives; ignore the rest | missingness ~ uniform within label | biased if missingness ~ frequency; variance | all | cheaper/step | AP on natural + balanced; report sampling rate |
| **D. PU (nnPU / prior-corrected)** | unlabelled (not negative) | non-negative PU risk with label prior π_ℓ | known/estimable π_ℓ per label | π misestimate ⇒ unstable on rare labels (π≈0) | all (loss-side) | 1x train (deferred) | AP + π source + stability |
| **E. ranking (pos vs sampled-unobserved)** | sampled unlabelled (lower-ranked) | pairwise/listwise (BPR / LambdaLoss) pos > sampled-unobs | only relative order matters | degenerate if too few pos (serious-rare); no calibration | all; natural fit for triage | 1x train (deferred) | Recall@K, Precision@K, serious-rare-restricted rank |
| **F. label-prior-corrected ranking** | unlabelled + prior shift | E + per-label prior/logit shift by π_ℓ | π_ℓ usable as prior | rare-label π unreliable | all | 1x train (deferred) | as E + per-band breakdown |

## Recommended minimum for Phase 5 (>= two modes, per spec)

- **B (downweighted-unobserved)** — cheapest, directly tests the "0 = negative" sensitivity with one
  scalar; reuses the existing ASL `clip`/`gamma_neg` knobs.
- **E (ranking, pos vs sampled-unobserved)** — aligns the objective with the actual product
  (triage/ranking), and its metrics (Recall@K, serious-rare-restricted rank) match the observation
  model (`s` is a ranking score, not a probability).

D (PU) is the scientifically strongest but the **per-label prior π_ℓ is unreliable for serious-rare**
(π≈0, near-zero positives) — flag as exploratory, not a headline.

## Guardrails

- No mode may relabel O=0 as "confirmed negative" in any artifact.
- Every sensitivity run must emit the `metric_language_guard.md` schema fields (esp.
  `zero_definition` and "how unobserved is treated").
- Sensitivity is for **robustness of the ranking conclusion**, not for a new performance headline.
