# Adjudication Ingestion & QC Harness (v0.1) — tooling only

This harness validates and merges **human reviewer decisions**. It does **not** adjudicate: it
never sets a final label from evidence or model scores. The gold standard begins only after real
independent reviewer decisions exist. Script: `scripts/ingest_adjudication_reviews_v0_1.py`.

## 1. How reviewers fill forms
Each reviewer takes a copy of `adjudication_package_v0_1/adjudication_form_v0_1.csv` (one row per
candidate, blank reviewer fields) and the matching packets in `adjudication_package_v0_1/packets/`,
and fills, per candidate: `reviewer_id`, `review_round`, `adjudication_status`,
`evidence_grade_final`, `confidence`, `ddi_specificity`, `confounding_risk`,
`evidence_sources_used`, `rationale`, `reviewer_notes`, `review_date`. Allowed values are in
`adjudication_package_v0_1/adjudication_form_v0_1_ALLOWED_VALUES.json`. `rationale` is **required**
for `confirmed` / `probable` / `unsupported`. Two reviewers work **independently**.

## 2. How to run QC
```
python scripts/ingest_adjudication_reviews_v0_1.py \
  --reviewer1 reviewer_1_completed_form.csv \
  --reviewer2 reviewer_2_completed_form.csv \
  [--senior senior_reviewer_completed_form.csv]
```
Validation checks: candidate_id is in `review_queue_v0_1`; allowed values only; required fields
complete; no duplicate candidate_id per reviewer; reviewer_id present; rationale present for
confirmed/probable/unsupported; review_date present. Outputs: `adjudication_qc_report.md`,
`adjudication_validation_errors.csv`. Rows with any error are **excluded** until corrected.

## 3. How agreement is computed
For candidates both reviewers validly reviewed, the harness writes `adjudication_agreement_v0_1.csv`
comparing `adjudication_status`, `evidence_grade_final`, `confidence`, `ddi_specificity`,
`confounding_risk`. A candidate is **mergeable only on EXACT agreement of status AND grade**
(`exact_agreement_mergeable = true`) — and even then no label is written by this step.

## 4. When third review is needed
A candidate goes to `consensus_queue_v0_1.csv` (`requires_consensus = true`) when status or grade
disagree, when either reviewer says `insufficient_evidence`, when `confounding_risk` differs
strongly (low vs high), or when any required field is incomplete. `requires_third_review = true`
when the disagreement is **material** — one reviewer in {confirmed, probable} and the other in
{unsupported, insufficient_evidence}, or a non-reconcilable split. The senior adjudicator resolves
these per `adjudication_package_v0_1/adjudication_conflict_resolution_v0_1.md`.

## 5. Why the script does not adjudicate automatically
Truth about a serious-rare DDI is a clinical judgement. The harness only **records and compares**
human decisions and routes conflicts. It never infers `confirmed`/`probable`/`unsupported` from
FAERS/PRR, label/PubMed keywords, or model scores — those are reviewer context, not verdicts.

## 6. How final labels will be produced later
`merge_consensus_labels()` is a **disabled / dry-run placeholder**. It refuses unless: two
reviewer forms exist, QC passed, agreement is computed, and consensus/third-review decisions are
provided for every non-exact-agreement candidate. Even with those, label-writing is intentionally
not enabled in v0.1. A future, explicitly-enabled run will: take exact-agreement rows + the senior
adjudicator's consensus rows, and emit the gold-standard label set (status + final grade) with full
provenance and append-only versioning. Positives become gold-standard only at confirmed/probable +
grade A/B.

## 7. Smoke test
`python scripts/ingest_adjudication_reviews_v0_1.py --smoke` builds synthetic forms for 4–5 dummy
candidates under `smoke_test/` and verifies: valid forms pass; invalid values fail; not-in-queue +
empty-rationale fail; exact agreement is detected; disagreement and insufficient_evidence go to the
consensus queue; **no final labels / no gold-standard file are produced**. Result in
`smoke_test/smoke_test_result.json`.

## Current state
No real reviewer forms exist yet, so the top-level `adjudication_qc_report.md`,
`adjudication_agreement_v0_1.csv`, and `consensus_queue_v0_1.csv` are **empty/awaiting**
placeholders; `merge_status.json` reports `merged=false (awaiting)`. The `smoke_test/output/` files
show what real outputs look like.
