# Specification — Gold-Standard Serious-Rare DDI Adverse-Event Evaluation Set

**Status:** design specification only. No modeling, no training, no predictor change, no
candidate pool built yet (the candidate build is the deferred Step 1 in §14). This document
defines the schema, inclusion/exclusion rules, evidence grading, and adjudication protocol to
be **accepted before** any build.

---

## 1. Purpose

- The current model is a **no-drop triage/ranking** system; its serious-rare predictions are
  uncalibrated and at the noise floor (multi-seed AUPRC ≈ 0.001; Phase-4 restricted Recall@15
  ≈ 0.02).
- **Detector / CDS claims require validated positives, validated controls, validated
  thresholds, and an expert-review protocol** — none of which exist today.
- **Serious-rare performance cannot be judged from raw TWOSIDES labels or model scores alone:**
  TWOSIDES tail labels are sparse/noisy, absence-of-report ≠ true absence, and the model score
  is an uncalibrated ranking signal. A curated, provenance-backed evaluation set is the
  foundation (roadmap item A in `clinical_decision_system_roadmap.md`).

## 2. Target task definition

**Input:** a drug pair (or a medication list expanded to its pairs).

**Output (per candidate):** a serious-rare DDI adverse-event candidate with — label severity,
frequency band, evidence status, and **detection-target status**.

**Classification target (the adjudicated truth label):**
| Class | Meaning |
|---|---|
| `confirmed_serious_rare_signal` | strong DDI-specific evidence (Grade A) |
| `probable_serious_rare_signal` | statistical signal + clinical plausibility (Grade B) |
| `possible_weak_signal` | weak/possible, needs review (Grade C) |
| `negative_unsupported_candidate` | unsupported or likely confounded (Grade D) |
| `insufficient_evidence_adjudication_required` | unknown / not yet adjudicated (Grade U) |

## 3. Inclusion criteria (candidate pool)

A (pair, side-effect) candidate qualifies if **all** of:
- side-effect severity ∈ {serious, severe, fatal} (from `label_index.severity`);
- label frequency band ∈ {rare, extreme} (TRAIN-frequency band, consistent with modeling);
- the drug pair exists in the TWOSIDES/RQ5 pair space (`rq5_full_pairs_dataset.csv`);
- **≥1 corroboration route** present: disproportionality evidence (RQ6 PRR/IC025) **OR**
  drug-label/source evidence **OR** literature/case-report evidence **OR** known-interaction
  evidence **OR** expert clinical plausibility. (Route presence is recorded; strength is graded
  in §6 — a candidate may enter the pool on one route and be adjudicated down.)

## 4. Exclusion criteria

Exclude:
- common, non-serious effects — **unless** explicitly used as controls (§8);
- ambiguous labels with no clinical meaning;
- labels with no mapped MedDRA name;
- duplicate synonymous labels unless mapped to a canonical MedDRA concept;
- signals explainable by monotherapy or confounding when **no DDI-specific** evidence exists;
- pairs that cannot be resolved to drug concepts (unresolved RxNorm).

## 5. Evidence sources

### A. Existing internal artifacts (available now)
| Source | Role | Strength | Limitations | Provenance fields |
|---|---|---|---|---|
| TWOSIDES / RQ5 labels (`rq5_full_*`) | candidate (pair, SE) universe + observed association | moderate (observational, spontaneous-report derived) | reporting bias; absence ≠ true negative; duplicates | `known_twosides_signal`, `pair_id`, `meddra_id` |
| RQ6 disproportionality (`rq6_label_signals.csv`) | statistical signal route | moderate | label-level max (PRR/IC025) not pair-specific; **ROR not currently computed per-label** | `prr`, `ic025`, (`ror`=null until computed), `n_signal_pairs` |
| Severity metadata (`label_index.severity`) | severity gate + grading input | heuristic (keyword map) | approximate; replaceable by expert map | `severity` |
| Frequency bands (`*_label_band_index`) | rare/extreme gate | derived from TRAIN freq | split-dependent | `frequency_band` |
| Model scores (materialized full-data ASL) | ranking/candidate prioritization only | weak (uncalibrated, noise floor) | NOT evidence of truth | `model_score` |
| Representation status (Stage 4) | coverage/quality context | n/a | not evidence | `representation_status_drug_*` |

### B. External / corroboration sources (design only — NOT scraped yet)
| Source | Role | Strength | Limitations | Provenance fields |
|---|---|---|---|---|
| FAERS-style disproportionality | independent statistical corroboration | moderate–high | reporting bias; access/compute | `evidence_sources[]` (id, stat, date) |
| Drug product labels (SPL/SmPC) | authoritative interaction/AE statements | high | coverage gaps; parsing | `evidence_sources[]` (label id, section) |
| Interaction databases | known-interaction route | high (curated) | licensing; not serious-rare-specific | `evidence_sources[]` (db, id) |
| Case reports / literature (PubMed) | DDI-specific causal evidence | high (per case) | sparse; manual review | `evidence_sources[]` (PMID, summary) |
| MedDRA / UMLS terminology | label normalization + grouping | high | licensing | `meddra_id`, mapped concept |
| Expert pharmacist / clinician | adjudication + plausibility | highest (for adjudicated truth) | cost; subjectivity → dual review | `adjudication_status`, reviewer notes |

## 6. Evidence grading system

| Grade | Definition |
|---|---|
| **A** | strong DDI-specific evidence from **multiple** sources (e.g., label statement + literature case + disproportionality) |
| **B** | statistical signal (disproportionality) **+** clinical plausibility |
| **C** | weak/possible signal; needs review |
| **D** | unsupported or likely confounded |
| **U** | unknown / insufficient evidence (default before adjudication) |

Grade is assigned per candidate from its recorded routes, then **confirmed or overridden** by
adjudication (§9). The route(s) and the basis for the grade are stored.

## 7. Positive set construction

- high-confidence serious-rare DDI labels;
- **minimum evidence grade A or B** (post-adjudication);
- must be mapped to a MedDRA ID/name;
- must preserve drug-pair identity (`pair_id`, both RxNorm ids);
- must store full evidence provenance (`evidence_sources[]`).

## 8. Negative / control set construction

Construct several control families (each labeled distinctly):
- **same drug pairs with unrelated serious-rare labels** (label-swapped controls);
- **common-label controls** (non-serious common effects on the same pairs);
- **random-label controls**;
- **drug-pair controls without serious-rare evidence**;
- **hard negatives** — similar drugs or similar labels but no evidence.

**Critical honesty rule (per requirement):** absence of a report is **NOT** treated as true
absence. Negative labels are stored as **`unsupported_control`** (not `true_negative`) unless
externally verified (e.g., a label/literature statement of non-association). Specificity (§11)
is computed **only** over credibly-verified negatives, and reported as such.

## 9. Adjudication protocol

- **Two independent reviewers** per candidate where feasible (blinded to model score).
- **Evidence packet** per candidate (see §10 fields + the raw `evidence_sources`).
- **Disagreement resolution:** a third adjudicator or consensus discussion; record the path.
- **Final adjudicated label:** confirmed / probable / possible / unsupported / uncertain.
- **Reviewer notes** + the **basis** for the decision are stored.
- **Versioned decisions:** every adjudication carries `version` + `created_at`; changes append,
  never overwrite (audit trail).

## 10. Dataset schema

One row per (pair, candidate side-effect):
```
pair_id, drug_1_rxnorm_id, drug_1_name, drug_2_rxnorm_id, drug_2_name,
meddra_id, side_effect_name, severity, frequency_band,
candidate_source, known_twosides_signal, prr, ror, ic025, model_score,
evidence_grade, adjudication_status, positive_negative_control_label,
evidence_sources (JSON list of {source, id, statement, date}),
representation_status_drug_1, representation_status_drug_2,
notes, version, created_at
```
Notes: `ror` is **null** until ROR is computed (RQ6 currently provides PRR + IC025 only);
`model_score` is the uncalibrated full-data ASL score and is for prioritization context only,
never an evidence field; `positive_negative_control_label` ∈ {positive, unsupported_control,
hard_negative, verified_negative}.

## 11. Evaluation metrics enabled

- serious-rare **sensitivity / recall** (over confirmed+probable positives);
- **precision / PPV**;
- **specificity** — only over credibly-verified negatives (not unsupported controls);
- **false-negative analysis** (missed confirmed positives, by evidence grade);
- **false-positive burden** (alerts per true positive at an operating point);
- **top-K serious-rare retrieval** (restricted ranking, the Phase-4 view);
- **evidence-grade-weighted recall** (A weighted > B > C);
- **calibration by evidence grade** (does score track adjudicated confidence?);
- **decision-threshold analysis** (sensitivity/specificity trade-off curve);
- **reviewer workload reduction** (how much of the candidate pool a threshold removes while
  retaining confirmed positives).

## 12. Minimum viable gold set (v0)

- **50–100** high-confidence positive serious-rare DDI events (Grade A/B);
- **100–300** control / unsupported candidates;
- **20–30** hard negatives;
- **5–10** demo-ready cases (for the product demo);
- **full provenance** on every row.

## 13. Effect on thesis / product roadmap

- **Current:** PV triage prototype; serious-rare claims are aspirational (no validated target).
- **After the gold set:** serious-rare **detection can be evaluated properly**; **thresholds can
  be selected** against a real sensitivity/specificity trade-off; **calibration becomes
  meaningful** (reliability vs adjudicated grade); **detector/CDS claims become testable**, not
  aspirational. This is the foundation that unblocks roadmap items B–F.

## 14. Immediate implementation plan (2 steps; only Step 1 is internal)

- **Step 1 — candidate pool from EXISTING artifacts only (no external scraping):** select
  (pair, SE) where severity ∈ {serious,severe,fatal} AND band ∈ {rare,extreme} AND in the RQ5
  pair space; attach RQ6 PRR/IC025, model score, representation status; assign provisional
  evidence grade (default U / C from internal routes); emit the §10 schema with
  `adjudication_status = pending`. Pure internal join — no modeling, no network.
- **Step 2 — evidence packets for manual/external review:** for each candidate, assemble the
  evidence packet (internal stats + placeholders for label/literature/expert routes) for
  adjudication. **Do not scrape large external sources unless explicitly approved.**

## 15. Stop conditions

Do **not** proceed to modeling (or to Step 1 build) until ALL are accepted:
- the **schema** (§10) is accepted;
- the **candidate selection rules** (§3/§4) are accepted;
- the **evidence grading** (§6) is accepted;
- the **minimum viable gold-set size** (§12) is agreed.

*No data was built and no model was run to produce this specification.*
