#!/usr/bin/env python
"""Build the reviewer recruitment + adjudication PILOT plan and candidate subset (docs only).

No labels, no adjudication, no modeling. Selects a 20-30 candidate pilot subset from the committed
review_queue_v0_1 and writes the pilot plan. Humans still adjudicate.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
QUEUE = GS / "review_queue_v0_1.csv"

PLAN = """# Reviewer Recruitment & Adjudication Pilot Plan v0.1

A SMALL real adjudication pilot on a 28-candidate subset of the review queue, BEFORE asking
reviewers to process all 305 candidates. No final labels are created by code; reviewers adjudicate.

## 1. Reviewer profile (ideal)
Two independent reviewers per candidate, drawn from:
- **clinical pharmacist** (medication review / DDI experience),
- **pharmacovigilance specialist** (signal detection, disproportionality literacy),
- **medication-safety physician**,
- **clinical pharmacologist**,
- **senior pharmacy resident with DDI experience**.
Required competencies: read MedDRA preferred terms; judge clinical plausibility and DDI specificity;
distinguish a statistical signal from causation; recognize indication confounding. A **senior
adjudicator** (clinical pharmacologist or PV physician) resolves disagreements.

## 2. Minimum pilot size — 28 candidates
- **8** demo candidates (workflow comprehension; representation-diverse),
- **10** A_strong_positive candidates,
- **5** B_uncertainty_confounding candidates,
- **5** C_control_purity candidates (the reclassified controls — test whether reviewers catch impurity).
See `reviewer_pilot_candidate_subset_v0_1.csv`.

## 3. Reviewer task
Each candidate is reviewed **independently by two reviewers** using: the evidence packet
(`adjudication_package_v0_1/packets/<id>.md`), the adjudication form
(`adjudication_form_v0_1.csv`), the reviewer guide, and the conflict protocol. Reviewers record
`adjudication_status`, `evidence_grade_final`, `confidence`, `ddi_specificity`, `confounding_risk`,
`evidence_sources_used`, `rationale`, `reviewer_notes`, `review_date`. They also log **time per
candidate** and free-text feedback.

## 4. Pilot goals (what we measure)
- whether the packet format is understandable,
- time per candidate,
- inter-reviewer agreement (status + grade),
- common disagreement reasons,
- whether the evidence in the packet is sufficient to decide,
- whether the external-evidence fields (FAERS/label/PubMed) are useful,
- whether the form needs revision.

## 5. Pilot outputs (expected)
- `reviewer_1_completed_form.csv`, `reviewer_2_completed_form.csv`,
- QC report from `scripts/ingest_adjudication_reviews_v0_1.py`,
- `adjudication_agreement_v0_1.csv`, `consensus_queue_v0_1.csv`,
- reviewer feedback notes (free text on clarity, sufficiency, time, suggested form edits).

## 6. Success criteria
The pilot succeeds if:
- reviewers complete forms without major confusion,
- **>80% of form rows pass QC on the first submission**,
- inter-reviewer agreement is measurable,
- disagreement reasons are interpretable,
- reviewers identify concrete missing-evidence needs,
- the packet/form is usable after only minor edits.

## 7. Reviewer invitation (template)
> **Subject:** Invitation — research pilot: adjudicating drug-drug-interaction adverse-event evidence
>
> Hello [Name],
>
> We are running a small **research pilot** to build an evaluation set of serious, rare
> drug-drug-interaction (DDI) adverse events. We would value your expert review of **~28 candidate
> DDI signals** (drug pair → side effect), each with a pre-assembled evidence packet (observed
> reports, disproportionality statistics, drug-label and literature pointers).
>
> **Time:** roughly **3–6 minutes per candidate** (~1.5–3 hours total), at your convenience.
> **What you'll do:** independently judge each candidate's evidence using a short form and a guide.
>
> This is **research only** — *not* clinical care. **No patient-specific decision is being made**,
> and there is **no diagnosis or treatment advice** involved. Your judgements help validate research
> methodology, and a second reviewer adjudicates each candidate independently.
>
> If you're willing, reply and we'll send the guide, form, and packets. Thank you!

## 8. Data / privacy statement
- **No patient identifiers** are involved. The materials are **drug-pair / adverse-event evidence
  packets** built from aggregate public/observational sources (TWOSIDES, FAERS counts, drug labels,
  PubMed references).
- This is **not clinical care** and **not a deployed clinical decision-support system**.
- Reviewer judgements are research annotations; no patient-level or PHI data are stored or processed.

## 9. Pilot subset selection
See `reviewer_pilot_candidate_subset_v0_1.csv` — the 28 candidates selected per §2, with bucket,
drug pair, side effect, severity/band, provisional grade, packet path, and internal/external flags.
Selection favors representation diversity (demo), strong RQ6+FAERS-supported positives (A),
malignancy/confounding cases (B), and reclassified/impure controls (C).

## 10. Stop conditions
Do NOT proceed to full (305-candidate) adjudication until:
- pilot reviewers complete the subset,
- ingestion/QC passes (>80% first-try),
- agreement/disagreement is reviewed,
- packet/form issues identified in the pilot are fixed.

**Guardrails:** not a gold standard yet; no candidate confirmed/probable/unsupported by code;
external evidence + model scores are reviewer context, not verdicts; human expert dual-review required.
"""


def main() -> int:
    q = pd.read_csv(QUEUE)
    cols = ["candidate_id", "review_order", "recommended_review_bucket", "revised_candidate_type",
            "drug_1_name", "drug_2_name", "side_effect_name", "severity", "frequency_band",
            "evidence_grade_initial", "rq6_signal_available", "faers_signal", "label_mention",
            "pubmed_count", "confounding_flag", "control_purity_flag"]
    q = q.sort_values("review_order")
    demo = q[q["recommended_review_bucket"] == "D_demo"].head(8)
    a = q[q["recommended_review_bucket"] == "A_strong_positive"].head(10)
    # B: favour malignancy/confounding cases that ALSO carry an external signal (hardest calls)
    b_all = q[q["recommended_review_bucket"] == "B_uncertainty_confounding"]
    b = pd.concat([b_all[b_all["confounding_flag"].astype(str).str.lower() == "true"],
                   b_all]).drop_duplicates("candidate_id").head(5)
    # C: the reclassified/impure controls first (the interesting purity tests)
    c_all = q[q["recommended_review_bucket"] == "C_control_purity"]
    c = pd.concat([c_all[c_all["control_purity_flag"].astype(str).str.lower() == "true"],
                   c_all]).drop_duplicates("candidate_id").head(5)

    sub = pd.concat([demo.assign(pilot_bucket="demo"), a.assign(pilot_bucket="A_strong_positive"),
                     b.assign(pilot_bucket="B_uncertainty_confounding"), c.assign(pilot_bucket="C_control_purity")])
    sub = sub.drop_duplicates("candidate_id")
    sub["packet_path"] = "adjudication_package_v0_1/packets/" + sub["candidate_id"] + ".md"
    out = sub[["pilot_bucket"] + cols + ["packet_path"]]
    out.to_csv(GS / "reviewer_pilot_candidate_subset_v0_1.csv", index=False)
    (GS / "reviewer_pilot_plan_v0_1.md").write_text(PLAN, encoding="utf-8")

    print("pilot subset:", len(out), "candidates")
    print(out["pilot_bucket"].value_counts().to_dict())
    print("-> reviewer_pilot_plan_v0_1.md ; reviewer_pilot_candidate_subset_v0_1.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
