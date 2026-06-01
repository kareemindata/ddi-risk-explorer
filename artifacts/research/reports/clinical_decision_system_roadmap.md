# Roadmap: From No-Drop PV Triage → Serious-Rare DDI Clinical Decision Support

**Strategic target (NOT achieved today):** *a validated serious-rare DDI adverse-event
detector and clinical decision-support (CDS) system.*

This document does **not** claim the current system is a detector or a CDS. It defines,
honestly and against the committed evidence, exactly what is required to legitimately
support that claim. Writing/strategy artifact only — no modeling.

Grounding evidence (committed): multi-seed serious-rare AUPRC ≈ 0.001 ("statistically
unresolved"); Phase-4 calibration ECE 0.14–0.28 (mean predicted ≈0.22 vs true rate ≈0.015);
serious-rare-restricted Recall@15 ≈ 0.02, @50 ≈ 0.07; HIGH-priority enrichment 2.18× over a
2.61% base. See `rq5_final_consolidation.md`, `product_eval/phase4_report.md`.

---

## 1. Current validated status (what is true today)

- **Full-data no-drop predictor** — all 211,989 pairs / 12,725 reachable labels modeled;
  predicts for non-graph drugs (biologics/electrolytes) via id/name/category, no fake graphs.
- **Pharmacovigilance triage** — severity-aware ranking + known RQ6 disproportionality
  (PRR/IC025) + provenance/audit per drug.
- **Uncalibrated ranking signals** — scores are NOT probabilities (Phase-4 ECE 0.14–0.28).
- **Serious-rare-restricted view** — the only usable serious-rare ranking (global Top-K is
  100% common-band); retrieval is at the noise floor (Recall@15 ≈ 0.02).
- **NOT yet a clinical decision system** — no calibrated risk, no validated thresholds, no
  external/prospective validation, no clinician-in-the-loop evidence, no regulatory pathway.

## 2. Target product status (the end-state claim)

- **Serious-rare detector** at a specified, validated sensitivity/specificity (or
  Recall/Precision) on a gold-standard evaluation set.
- **Calibrated clinical risk output** — calibrated probabilities OR validated, monotonic risk
  categories with reported reliability.
- **Clinical decision-support workflow** — clinician-facing recommendations with the basis
  shown, integrated into a medication-review task.
- **Validated operating thresholds** — chosen against an explicit sensitivity/specificity
  trade-off and a stated intended use.
- **Clinician-facing recommendation logic** — transparent, reviewable, overridable.
- **Safety monitoring + audit trail** — post-deployment surveillance, drift detection, and a
  full provenance ledger (the current audit layer extended).

## 3. Evidence gap between current and target (what is missing)

| # | Missing evidence | Current state |
|---|---|---|
| 1 | Reliable serious-rare DETECTION performance | AUPRC ≈ 0.001 (noise floor); Recall@15 ≈ 0.02 |
| 2 | Calibrated probabilities OR validated risk categories | uncalibrated (ECE 0.14–0.28); only a 2.18× enriched ranking |
| 3 | Prospective or external validation | none — single cold-drug TWOSIDES split only |
| 4 | Clinical expert review | none |
| 5 | Patient/encounter-level medication-list validation | none — pair-level research metrics only |
| 6 | False-positive / false-negative analysis | not done at an operating point |
| 7 | Threshold selection against a clinical objective | percentile thresholds only (triage ordering, not a clinical cutoff) |
| 8 | Safety-impact evaluation (does it improve review?) | none |
| 9 | Regulatory strategy | none |
| 10 | Human-factors / usability testing | none |
| 11 | Monitoring / post-deployment surveillance | none |

## 4. Technical roadmap (ranked)

| Rank | Work | Why it's required | Gate |
|---|---|---|---|
| **A** | **Gold-standard serious-rare evaluation set** — curate a trustworthy labeled serious-rare DDI benchmark (disproportionality + drug-label/literature corroboration + expert adjudication) | You cannot claim a detector at any sensitivity/specificity without a trustworthy target; current TWOSIDES tail labels are noisy/sparse. Unblocks measuring B/C/D. | foundational |
| **B** | **Rich MedDRA/UMLS label semantics** (hierarchy/relations/definitions; replace lexical TF-IDF) | The multi-seed + Stage-3C results localized the bottleneck here; highest-value modeling lever for serious-rare signal. | needs A |
| **C** | **Encoder fine-tuning** (unfreeze GINE; current results are frozen-feature) | Removes the biggest modeling limitation; expensive, must be multi-seeded. | needs A |
| **D** | **Calibration + thresholding** (isotonic/Platt; operating-point selection) | Turns scores into calibrated risk / validated categories with a chosen sensitivity/specificity. | needs A, gains from B/C |
| **E** | **External validation** (independent DDI source; encounter-level med lists) | Generalization beyond one TWOSIDES split; required for any clinical claim. | needs A–D |
| **F** | **Clinician-in-the-loop review study** | Establishes usefulness + the recommendation basis; expert adjudication of FPs/FNs. | needs A–D |
| **G** | **Prospective silent-mode pilot** | Real-world performance without acting on outputs; safety-impact signal. | needs E, F |
| **H** | **Regulatory / quality-management documentation** | Intended use, risk management, validation dossier, post-market plan. | parallel from D onward |

Cross-cutting rule (locked): every modeling change (B/C/D) is re-tested with **multi-seed
confidence intervals** before any superiority/adoption claim.

## 5. Product roadmap (stages)

- **v0 — research demo / triage prototype (CURRENT).** Full-data no-drop predictor +
  serious-rare-restricted ranking + evidence/provenance + explainability. Uncalibrated.
- **v1 — pharmacovigilance decision-support pilot.** Adds gold-standard eval (A), calibration
  (D) as risk categories, FP/FN analysis, clinician feedback loop; PV-team-facing, not
  patient-facing.
- **v2 — validated serious-rare detection assistant.** Adds improved signal (B/C), external
  validation (E), and a clinician review study (F) → a detector with REPORTED operating
  characteristics under defined conditions.
- **v3 — regulated clinical decision-support system.** Adds prospective pilot (G) + regulatory
  /QMS pathway (H): intended use, validation dossier, human factors, post-market monitoring.

## 6. Claims ladder (per stage)

| Stage | CAN claim | CANNOT claim |
|---|---|---|
| **v0 (now)** | no-drop full-data risk triage; candidate serious-rare risk **surfacing/ranking**; evidence/provenance audit; transparent uncertainty | guaranteed serious-rare detection; clinical decision authority; calibrated probability; any sensitivity/specificity |
| **v1** | calibrated **risk categories** with reported reliability on a gold-standard set; FP/FN profile at a stated operating point; PV-workflow decision-support | autonomous detection; patient-facing clinical decisions; external generalization |
| **v2** | **serious-rare detector at a specified Recall/Precision (or sensitivity/specificity)**; validated operating thresholds; externally-validated performance under defined conditions | regulated clinical use; deployment without clinician oversight |
| **v3** | **clinical decision-support under a defined intended use**, with validation evidence, human-factors testing, and post-market monitoring | use outside the validated intended-use envelope; replacement of clinician judgement |

**Hard rule:** detector/CDS claims (v2/v3) are made ONLY after the corresponding validation
(A–H) exists and is reported with uncertainty. No claim precedes its evidence.

## 7. Regulatory / safety positioning (not legal advice)

Claiming "clinical decision support" or "serious-rare detection" moves the product into a
regulated medical-software space and would require (at minimum):
- an explicit **intended use** statement (population, setting, decision supported);
- **validation evidence** (analytical + clinical) on representative data;
- a **risk-management** process (hazard analysis, mitigations, residual-risk acceptance);
- **human-factors / usability** evidence (safe use, error modes);
- **post-market monitoring** / surveillance and drift detection;
- **clinician review of the basis** for each recommendation (the audit layer supports this);
- documented **limitations** and out-of-scope conditions.
This is a pathway to scope and resource, not a claim we satisfy any of it today.

## 8. Thesis reframing

The thesis must **not** present the current model as a clinical decision system. It is framed
as: *"Designing the evidence, audit, and validation pathway from no-drop pharmacovigilance
triage toward serious-rare DDI clinical decision support."* The contribution is the rigorous,
CI-gated, audited methodology (no-drop full-data system + honest negative/unresolved results +
the validation roadmap), not a premature performance claim. The honest current finding — that
serious-rare is at the noise floor and uncalibrated — is part of the contribution: it defines
the gap the pathway must close.

## 9. Immediate next step (single highest-value)

**Build the gold-standard serious-rare DDI evaluation set (roadmap item A).** Rationale: every
detector/CDS claim, every threshold, and every modeling improvement (B/C/D) is unmeasurable and
unprovable without a trustworthy serious-rare target — the current TWOSIDES tail labels are
sparse/noisy and yield AUPRC at the noise floor. A curated benchmark (disproportionality +
drug-label/literature corroboration + expert adjudication, with explicit inclusion rules and
provenance) is the foundation that unblocks calibration, signal improvement, and external
validation, and it directly advances the thesis's actual contribution (the evidence/validation
pathway). It is a **data/evaluation build, not new modeling** — consistent with "do not run
modeling yet." Recommended first deliverable: a documented spec + a v0 curated subset with
inter-source agreement statistics.
