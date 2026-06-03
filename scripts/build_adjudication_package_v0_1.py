#!/usr/bin/env python
"""Build the human dual-reviewer adjudication package for review_queue_v0_1 (preparation only).

NO adjudication, NO final labels by code, NO grade upgrades, NO modeling, NO scraping. Packages
the committed v0.1 review queue + evidence packets into reviewer-ready materials. Humans adjudicate.

Output: artifacts/research/gold_standard/adjudication_package_v0_1/
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
PKG = GS / "adjudication_package_v0_1"
PKT_JSON = GS / "evidence_packets_v0"
QUEUE = GS / "review_queue_v0_1.csv"
POOL = GS / "serious_rare_candidate_pool_v0_1.csv"
BATCHES = {"A_strong_positive": "batch_A_strong_positive.csv", "B_uncertainty_confounding": "batch_B_uncertainty_confounding.csv",
           "C_control_purity": "batch_C_control_purity.csv", "D_demo": "batch_D_demo.csv"}

GUIDE = """# Reviewer Guide — Serious-Rare DDI Adjudication v0.1

## Project purpose
We are building a **gold-standard evaluation set** of serious, rare drug-drug-interaction (DDI)
adverse events, to later validate a serious-rare DDI detector. Your task is to adjudicate whether
each candidate (drug pair -> serious-rare side effect) is a real DDI signal, using the evidence
packet. **This is human expert review; nothing here is auto-decided.**

## What counts as serious-rare DDI evidence
A candidate is stronger when evidence is **DDI-specific** (the COMBINATION, not either drug alone)
and **serious-rare** (severity serious/severe/fatal AND a rare/extreme frequency band). Evidence
types, strongest to weakest for causation:
1. A drug-label / SmPC interaction statement, or a published case report attributing the event to
   the combination (DDI-specific).
2. Independent disproportionality (FAERS) for the pair+event — a STATISTICAL signal.
3. Internal TWOSIDES association + RQ6 disproportionality — observational, reporting-bias prone.
4. Model serious-rare ranking — **context only, NOT evidence.**

## How to read an evidence packet
Each packet (`packets/<candidate_id>.md`) has: candidate summary; internal evidence (TWOSIDES /
RQ6 PRR-IC025 / model rank); external evidence (FAERS counts+PRR/ROR, drug-label mention+snippet,
PubMed PMIDs); representation status; model context; limitations; reviewer questions; and blank
adjudication fields. Read the whole packet before deciding.

## Interpreting each evidence source
- **TWOSIDES**: the pair was observed with the event in spontaneous reports. Observed != caused.
- **RQ6 PRR/IC025**: label-level disproportionality; a signal, not pair-causal, and reporting-bias prone.
- **FAERS (openFDA)**: independent disproportionality for the pair+event. **A statistical signal,
  NOT causality.** High PRR can be entirely indication confounding (see below).
- **PubMed / drug label keyword hits**: WEAK unless you actually read the source. A keyword match
  is not a statement of association; verify the PMID / label section before relying on it.
- **model_score / serious_rare_rank**: an UNCALIBRATED model output. **NOT evidence.** Ignore for truth.

## Why FAERS disproportionality is NOT causality
FAERS is spontaneous reports: subject to reporting bias, notoriety bias, and **indication
confounding** — e.g. two chemo drugs co-reported with "cancer progression" produce a huge PRR that
reflects the shared disease/treatment, not a DDI. A statistical signal is a reason to REVIEW, not to confirm.

## Why model_score is not evidence
The model is at the serious-rare noise floor and uncalibrated (Phase-4). It ranks candidates for
triage; it does not establish truth. Do not let it influence your adjudication.

## Why unsupported controls are NOT true negatives
"unsupported_control" means we found no internal support — NOT that the association is disproven.
Absence of a report is not absence of effect. Some controls carry external signals and are flagged
for purity review. Do not treat controls as ground-truth negatives.

## How to flag confounding (`confounding_risk`)
Set HIGH when the event is a malignancy/disease-progression term and a drug is an oncology /
supportive-care agent (shared indication), or when the apparent signal is explained by the
underlying disease or co-medication rather than the interaction. MEDIUM when plausible but unclear; LOW when unlikely.

## How to judge DDI specificity (`ddi_specificity`)
definite = evidence explicitly attributes the event to the COMBINATION; probable = combination
strongly implicated; possible = could be either-drug or interaction; unlikely = explained by
monotherapy/indication; unclear = cannot tell. Single-drug or indication explanations LOWER specificity.

## How to record uncertainty
Use `confidence` (low/medium/high) for your certainty in the decision, and `adjudication_status`
= insufficient_evidence whenever the packet does not let you decide. It is correct and expected to
return insufficient_evidence often at v0.1 — do NOT force a confirmed/unsupported call.

## Decision fields (record in the form)
adjudication_status (confirmed/probable/possible/unsupported/insufficient_evidence),
evidence_grade_final (A/B/C/D/U), confidence, ddi_specificity, confounding_risk,
evidence_sources_used, rationale, reviewer_notes, review_date. See the conflict-resolution
protocol for dual-review and consensus.
"""

PROTOCOL = """# Adjudication Conflict-Resolution Protocol v0.1

## Reviewers
- **Two independent reviewers** per candidate (blinded to each other and to model_score where feasible),
  recorded as `assigned_reviewer_1` / `assigned_reviewer_2` in `adjudication_tracking_v0_1.csv`.
- A **third reviewer / senior adjudicator** resolves disagreements.

## Agreement
- If both reviewers give the SAME `adjudication_status` (and compatible `evidence_grade_final`),
  that is the **consensus_status** (agreement_status = agree). Record final_grade from the agreed grade.

## Disagreement
- If statuses differ (e.g. probable vs unsupported), set agreement_status = disagree and
  needs_third_review = yes. The senior adjudicator reviews both rationales + the packet and sets the
  **consensus_status** + final_grade, recording a resolution note. Adjacent grades (e.g. B vs C) may
  be reconciled by discussion; non-adjacent (confirmed vs unsupported) always escalate.

## Insufficient evidence
- If either reviewer marks insufficient_evidence and the other is not "confirmed", the consensus is
  **insufficient_evidence** (the candidate stays unadjudicated/U, NOT unsupported). It may be
  re-queued if external evidence is later added (licensed sources / expert input).

## Consensus label + grade
- consensus_status in {confirmed, probable, possible, unsupported, insufficient_evidence};
  final_grade in {A, B, C, D, U}. Positives become gold-standard only at confirmed/probable + grade A/B.

## Versioning
- Each decision carries reviewer ids + review_date + review_round. Decisions are APPEND-ONLY:
  a re-review creates review_round = n+1; prior rounds are retained (audit trail). No decision is
  overwritten; the provisional v0 grades are never edited.
"""


def md_packet(pk: dict) -> str:
    ie = pk.get("internal_evidence", {}); ee = pk.get("external_evidence", {})
    fa = (ee.get("faers_disproportionality") or {}); lab = (ee.get("drug_label_statement") or {}); lit = (ee.get("literature_case_reports") or {})
    q = "\n".join(f"- {x}" for x in pk.get("reviewer_questions", []))
    return f"""# Adjudication Packet — {pk['candidate_id']}

**NOT adjudicated. Provisional only. Model score is context, not evidence. Do not auto-decide.**

## Candidate
{pk['drug_1']['name']} ({pk['drug_1']['rxnorm_id']}) + {pk['drug_2']['name']} ({pk['drug_2']['rxnorm_id']})
-> **{pk['side_effect']['name']}** (MedDRA {pk['side_effect']['meddra_id']})
- severity: **{pk['severity']}** | band: **{pk['frequency_band']}** | type: {pk['candidate_type']}
- provisional grade: **{pk['provisional_evidence_grade']}** | adjudication: {pk['adjudication_status_initial']}

## Internal evidence
- TWOSIDES observed: {ie.get('twosides_observed')} | RQ6 signal: {ie.get('rq6_signal')} (PRR {ie.get('prr')}, IC025 {ie.get('ic025')})
- model serious-rare rank {ie.get('serious_rare_rank')} (score {ie.get('model_score')}, **uncalibrated context, NOT evidence**)
- Phase-4 priority: {ie.get('phase4_priority_bucket')}

## External evidence (free public sources; recorded for review only)
- FAERS: co-reports {fa.get('coreport_count')}, pair {fa.get('pair_report_count')}, **PRR {fa.get('computed_prr')}, ROR {fa.get('computed_ror')}** ({fa.get('status')}) — statistical signal, NOT causality
- drug label: {lab.get('status')} (other drug mentioned: {lab.get('other_drug_mentioned')}, event mentioned: {lab.get('event_term_mentioned')}) — keyword hit is WEAK unless read
- PubMed: {lit.get('count')} hits, PMIDs {lit.get('top_pmids')} — verify before relying
- corroboration: **{ee.get('external_corroboration_status')}** | confounding-risk flag: {ee.get('possible_indication_confounding')}
- licensed (MedDRA/UMLS/interaction DBs): reserved, not retrieved

## Representation status
{pk['drug_1']['representation_status']} + {pk['drug_2']['representation_status']}

## Known limitations
- Internal + free-external only; no expert review; FAERS reporting bias + indication confounding;
  unsupported controls are not true negatives; absence is not disproof.

## Reviewer questions
{q}

## Adjudication (fill in the form; do NOT edit this packet)
- adjudication_status: ____ (confirmed/probable/possible/unsupported/insufficient_evidence)
- evidence_grade_final: ____ (A/B/C/D/U)   confidence: ____   ddi_specificity: ____   confounding_risk: ____
- evidence_sources_used: ____   rationale: ____   reviewer_id/date: ____
"""


def main() -> int:
    PKG.mkdir(parents=True, exist_ok=True); (PKG / "packets").mkdir(exist_ok=True)
    q = pd.read_csv(QUEUE)
    pool = pd.read_csv(POOL, dtype=str).set_index("candidate_id")

    (PKG / "adjudication_reviewer_guide_v0_1.md").write_text(GUIDE, encoding="utf-8")
    (PKG / "adjudication_conflict_resolution_v0_1.md").write_text(PROTOCOL, encoding="utf-8")

    # candidates in the 4 named review batches (A/B/C/D) = the review set
    review = q[q["recommended_review_bucket"].isin(BATCHES)].copy()

    # form template (pre-filled candidate_id, blank reviewer fields)
    form_cols = ["candidate_id", "reviewer_id", "review_round", "adjudication_status", "evidence_grade_final",
                 "confidence", "ddi_specificity", "confounding_risk", "evidence_sources_used", "rationale",
                 "reviewer_notes", "review_date"]
    form = pd.DataFrame({"candidate_id": review["candidate_id"]})
    for c in form_cols[1:]:
        form[c] = ""
    form.to_csv(PKG / "adjudication_form_v0_1.csv", index=False)
    (PKG / "adjudication_form_v0_1_ALLOWED_VALUES.json").write_text(json.dumps({
        "adjudication_status": ["confirmed", "probable", "possible", "unsupported", "insufficient_evidence"],
        "evidence_grade_final": ["A", "B", "C", "D", "U"], "confidence": ["low", "medium", "high"],
        "ddi_specificity": ["definite", "probable", "possible", "unlikely", "unclear"],
        "confounding_risk": ["low", "medium", "high"]}, indent=2))

    # batch files
    bcols = ["candidate_id", "review_order", "recommended_review_bucket", "revised_candidate_type",
             "drug_1_name", "drug_2_name", "side_effect_name", "severity", "frequency_band",
             "evidence_grade_initial", "rq6_signal_available", "faers_signal", "label_mention", "pubmed_count",
             "confounding_flag", "control_purity_flag"]
    for bucket, fname in BATCHES.items():
        sub = q[q["recommended_review_bucket"] == bucket].copy()
        sub["packet_path"] = "adjudication_package_v0_1/packets/" + sub["candidate_id"] + ".md"
        sub[bcols + ["packet_path"]].to_csv(PKG / fname, index=False)

    # markdown packets for the review set
    n_md = 0
    for cid in review["candidate_id"]:
        jf = PKT_JSON / f"{cid}.json"
        if jf.exists():
            (PKG / "packets" / f"{cid}.md").write_text(md_packet(json.loads(jf.read_text())), encoding="utf-8")
            n_md += 1

    # tracking sheet (one row per review candidate; blank assignments)
    trk = pd.DataFrame({"candidate_id": review["candidate_id"]})
    for c in ["assigned_reviewer_1", "assigned_reviewer_2", "reviewer_1_status", "reviewer_2_status",
              "agreement_status", "consensus_status", "final_grade", "needs_third_review", "notes"]:
        trk[c] = ""
    trk.to_csv(PKG / "adjudication_tracking_v0_1.csv", index=False)

    # readiness + summary report
    by_bucket = q["recommended_review_bucket"].value_counts().to_dict()
    rep = ["# Adjudication Package v0.1 — Summary & Readiness\n",
           "Preparation ONLY. No gold-standard labels created. No candidate confirmed/probable/unsupported "
           "by code. Model scores are context only. External evidence supports review but does not decide "
           "truth. Human expert dual-review is required.\n",
           "## Contents\n- adjudication_reviewer_guide_v0_1.md\n- adjudication_form_v0_1.csv (+ ALLOWED_VALUES.json)\n"
           "- batch_A/B/C/D_*.csv\n- packets/<candidate_id>.md\n- adjudication_conflict_resolution_v0_1.md\n"
           "- adjudication_tracking_v0_1.csv\n",
           "## Counts\n",
           f"- candidates packaged for review (batches A-D): {len(review)}\n"
           f"- markdown packets generated: {n_md}\n"
           f"- by review bucket: {by_bucket}\n"
           f"- by provisional grade: {q['evidence_grade_initial'].value_counts().to_dict()}\n"
           f"- by revised candidate type: {q['revised_candidate_type'].value_counts().to_dict()}\n"
           f"- by confounding flag: {q['confounding_flag'].value_counts().to_dict()}\n"
           f"- by control purity flag: {q['control_purity_flag'].value_counts().to_dict()}\n",
           "## Readiness checklist\n",
           f"- [x] reviewer guide written\n- [x] form template + allowed values\n- [x] 4 review batches (A/B/C/D)\n"
           f"- [x] {n_md} human-readable packets\n- [x] conflict-resolution protocol\n- [x] tracking sheet (blank assignments)\n"
           "- [ ] reviewers assigned (human step)\n- [ ] dual review completed (human step)\n- [ ] consensus + final grades (human step)\n",
           "## Limitations\n- Not a gold standard yet; not adjudication.\n- External evidence is not proof; FAERS is not "
           "causality; controls are not true negatives; malignancy flags are confounding-risk flags.\n- Free external "
           "sources only; licensed sources reserved.\n",
           "## Next step\n- Assign two independent reviewers per candidate in adjudication_tracking_v0_1.csv and begin "
           "dual review with the form + packets; resolve per the conflict protocol. No code will set final labels.\n"]
    (PKG / "adjudication_package_v0_1_report.md").write_text("\n".join(rep), encoding="utf-8")

    print(f"package -> {PKG.relative_to(ROOT)}")
    print(f"review candidates (A-D): {len(review)} | md packets: {n_md} | buckets: {by_bucket}")
    print("guardrail: no labels set by code; provisional grades UNCHANGED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
