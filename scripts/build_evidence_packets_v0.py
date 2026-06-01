#!/usr/bin/env python
"""Step 2 — internal evidence packets for serious-rare candidate pool v0 (NOT a gold standard).

Packaging only. No modeling, no training, no predictor change, no external scraping, NO
adjudication, NO grade upgrades. Transforms serious_rare_candidate_pool_v0.csv into
reviewer-ready packets (internal evidence + reserved external/adjudicator fields) for LATER
human/external review.

Outputs (artifacts/research/gold_standard/):
  evidence_packets_v0/<candidate_id>.json     one packet per candidate
  demo_evidence_packets_v0/<candidate_id>.md   human-readable, demo-ready only
  evidence_packet_index_v0.csv                 index + recommended_review_order
  adjudication_template_v0.csv                 empty reviewer template (allowed values)
  evidence_packets_v0_report.md                summary + limitations
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
POOL = GS / "serious_rare_candidate_pool_v0.csv"
PKT_DIR = GS / "evidence_packets_v0"
DEMO_DIR = GS / "demo_evidence_packets_v0"
SERIOUS = ("serious", "severe", "fatal")


def _f(x):
    return None if (x is None or (isinstance(x, float) and np.isnan(x))) else x


def reviewer_questions(r, is_control):
    d1, d2, se = r["drug_1_name"], r["drug_2_name"], r["side_effect_name"]
    if is_control:
        return [
            f"Is the ABSENCE of evidence for '{se}' with {d1} + {d2} credible, or merely unreported? "
            "(Do NOT assume true negative — absence of report is not absence of effect.)",
            "Is there any external label/literature statement of NON-association that would justify a verified negative?",
            f"Could '{se}' plausibly arise from {d1} or {d2} as monotherapy (i.e. not DDI-specific)?",
        ]
    return [
        f"Is there DDI-SPECIFIC evidence (not monotherapy / confounding) linking '{se}' to the COMBINATION {d1} + {d2}?",
        f"Does the product label / SmPC of {d1} or {d2} mention '{se}' or this interaction?",
        f"Are there case reports / literature (e.g. PubMed) for {d1} + {d2} -> '{se}'?",
        f"Is the severity classification ('{r['severity']}') clinically appropriate for '{se}'?",
        "Could the observed association be confounded by indication, disease, or co-medication?",
        f"Does the RQ6 disproportionality (PRR {_f(r['prr'])}, IC025 {_f(r['ic025'])}) reflect a pair-specific signal or a label-level artifact?",
    ]


def internal_summary(r, is_control):
    parts = [
        f"TWOSIDES-observed for this pair: {bool(r['twosides_positive'])}.",
        f"RQ6 disproportionality: PRR={_f(r['prr'])}, IC025={_f(r['ic025'])}, ROR={_f(r['ror'])} (null; not computed), "
        f"known_signal={bool(r['rq6_signal_available'])}.",
        f"Model serious-rare rank: {_f(r['serious_rare_rank'])} (score {_f(r['model_score'])}, UNCALIBRATED "
        "prioritization context — NOT evidence).",
        f"Phase-4 priority: {_f(r['phase4_priority_bucket'])} ({r['phase4_priority_rationale']}).",
        f"Representation: {r['representation_status_drug_1']} + {r['representation_status_drug_2']}.",
    ]
    if is_control:
        parts.append("CONTROL: no internal support; this is an UNSUPPORTED control, not a verified true negative.")
    return " ".join(parts)


def uncertainty_summary(is_control):
    base = ("Internal evidence only; no external corroboration; no expert adjudication. Model score is an "
            "uncalibrated ranking signal (Phase-4 noise floor), NOT evidence of truth. Provisional grade is "
            "pre-adjudication and may be confirmed or overridden.")
    if is_control:
        base += " Unsupported controls are NOT true negatives (absence of report != true absence)."
    return base


def main() -> int:
    PKT_DIR.mkdir(parents=True, exist_ok=True); DEMO_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(POOL, dtype=str)
    # typed helpers
    for c in ("twosides_positive", "rq6_signal_available", "demo_ready"):
        df[c] = df[c].map(lambda v: str(v).lower() == "true")
    df["prr"] = pd.to_numeric(df["prr"], errors="coerce"); df["ic025"] = pd.to_numeric(df["ic025"], errors="coerce")

    # ---- review-order ranking ----
    type_rank = {"candidate_positive_unverified": 0, "hard_negative_candidate": 1, "unsupported_control": 2, "common_control": 3}
    grade_rank = {"provisional_B_candidate": 0, "provisional_C_candidate": 1, "provisional_D_unsupported": 2,
                  "not_applicable_common_control": 3}
    band_rank = {"extreme": 0, "rare": 1, "common": 2}
    prio_rank = {"high": 0, "medium": 1, "low": 2}
    df["_key"] = list(zip(
        df["positive_negative_control_label"].map(lambda x: type_rank.get(x, 9)),
        (~df["demo_ready"]).astype(int),
        df["evidence_grade_initial"].map(lambda x: grade_rank.get(x, 9)),
        df["frequency_band"].map(lambda x: band_rank.get(x, 9)),
        (~df["rq6_signal_available"]).astype(int),
        df["phase4_priority_bucket"].map(lambda x: prio_rank.get(x, 9)),
    ))
    df = df.sort_values("_key").reset_index(drop=True)
    df["recommended_review_order"] = np.arange(1, len(df) + 1)

    def repcat(r):
        a, b = r["representation_status_drug_1"], r["representation_status_drug_2"]
        if a.startswith("non_graph") or b.startswith("non_graph"):
            return "non_graph"
        if "recovered_single_graph" in (a, b):
            return "recovered"
        if "component_graphs" in (a, b):
            return "component"
        return "graph"

    index_rows = []
    for _, r in df.iterrows():
        is_control = r["positive_negative_control_label"] != "candidate_positive_unverified"
        packet = {
            "candidate_id": r["candidate_id"], "pair_id": r["pair_id"],
            "drug_1": {"rxnorm_id": r["drug_1_rxnorm_id"], "name": r["drug_1_name"],
                       "representation_status": r["representation_status_drug_1"]},
            "drug_2": {"rxnorm_id": r["drug_2_rxnorm_id"], "name": r["drug_2_name"],
                       "representation_status": r["representation_status_drug_2"]},
            "side_effect": {"name": r["side_effect_name"], "meddra_id": r["meddra_id"]},
            "severity": r["severity"], "frequency_band": r["frequency_band"],
            "candidate_type": r["positive_negative_control_label"],
            "provisional_evidence_grade": r["evidence_grade_initial"],
            "adjudication_status_initial": r["adjudication_status_initial"],
            "internal_evidence": {
                "twosides_observed": bool(r["twosides_positive"]),
                "rq6_signal": bool(r["rq6_signal_available"]),
                "prr": _f(r["prr"]), "ic025": _f(r["ic025"]),
                "ror": None,  # not computed
                "model_score": _f(r["model_score"]),
                "model_score_role": "prioritization_context_not_evidence",
                "serious_rare_rank": _f(r["serious_rare_rank"]),
                "phase4_priority_bucket": _f(r["phase4_priority_bucket"]),
                "phase4_priority_rationale": r["phase4_priority_rationale"],
                "known_vs_predicted": r["known_vs_predicted"],
                "evidence_sources_internal": json.loads(r["evidence_sources_internal"]),
            },
            "internal_evidence_summary": internal_summary(r, is_control),
            "uncertainty_limitation_summary": uncertainty_summary(is_control),
            "reviewer_questions": reviewer_questions(r, is_control),
            "external_evidence_RESERVED": {
                "faers_disproportionality": None, "drug_label_statement": None,
                "interaction_database_entry": None, "literature_case_reports": None,
                "meddra_umls_mapping": None, "expert_clinical_plausibility": None},
            "adjudicator_notes_RESERVED": {
                "reviewer_id": None, "adjudication_status": None, "evidence_grade_final": None,
                "confidence": None, "rationale": None, "suspected_confounding": None,
                "ddi_specificity": None, "external_sources_checked": None, "notes": None, "review_date": None},
            "version": "v0", "is_demo_ready": bool(r["demo_ready"]),
            "DISCLAIMER": ("Internal candidate packet — NOT a gold standard, NOT adjudicated. Model score is "
                           "not evidence. Controls are not verified true negatives."),
        }
        ppath = PKT_DIR / f"{r['candidate_id']}.json"
        ppath.write_text(json.dumps(packet, indent=2, default=str))
        index_rows.append({
            "candidate_id": r["candidate_id"], "packet_path": str(ppath.relative_to(ROOT)).replace("\\", "/"),
            "candidate_type": r["positive_negative_control_label"], "evidence_grade_initial": r["evidence_grade_initial"],
            "severity": r["severity"], "frequency_band": r["frequency_band"],
            "has_rq6_signal": bool(r["rq6_signal_available"]), "has_twosides_signal": bool(r["twosides_positive"]),
            "priority_bucket": r["phase4_priority_bucket"], "representation_category": repcat(r),
            "recommended_review_order": int(r["recommended_review_order"])})

    idx = pd.DataFrame(index_rows).sort_values("recommended_review_order")
    idx.to_csv(GS / "evidence_packet_index_v0.csv", index=False)

    # ---- demo-ready markdown packets ----
    demo = df[df["demo_ready"]]
    for _, r in demo.iterrows():
        is_control = r["positive_negative_control_label"] != "candidate_positive_unverified"
        md = [f"# Evidence Packet (demo) — {r['candidate_id']}\n",
              "**INTERNAL — not a gold standard, not adjudicated. Model score is not evidence.**\n",
              f"## Candidate\n{r['drug_1_name']} ({r['drug_1_rxnorm_id']}) + {r['drug_2_name']} "
              f"({r['drug_2_rxnorm_id']}) → **{r['side_effect_name']}** (MedDRA {r['meddra_id']})\n",
              f"- severity: **{r['severity']}** · band: **{r['frequency_band']}** · type: {r['positive_negative_control_label']}\n"
              f"- provisional grade: **{r['evidence_grade_initial']}** · adjudication: {r['adjudication_status_initial']}\n",
              "## Why this candidate matters\n",
              f"A {r['severity']}, {r['frequency_band']}-band serious-rare adverse event proposed for the drug "
              f"COMBINATION — exactly the tail signal a frequency-filtered checker would drop. "
              + ("Internally corroborated (TWOSIDES + RQ6 disproportionality)." if r["rq6_signal_available"]
                 else "Internally observed but without an RQ6 disproportionality signal.") + "\n",
              "## What is known internally\n",
              f"- {internal_summary(r, is_control)}\n",
              "## What is unknown\n",
              "- No external corroboration (FAERS / drug label / interaction DB / literature).\n"
              "- No expert clinical adjudication of DDI-specificity or confounding.\n"
              "- Whether the model's low/uncalibrated score reflects true weak risk or just noise-floor performance.\n",
              "## What external evidence would be needed\n",
              "- A drug-label / SmPC statement, a published case report, or independent (FAERS) disproportionality, "
              "plus expert review of plausibility and confounding.\n",
              "## Adjudication questions\n"] + [f"- {q}" for q in reviewer_questions(r, is_control)]
        (DEMO_DIR / f"{r['candidate_id']}.md").write_text("\n".join(md), encoding="utf-8")

    # ---- adjudication template ----
    tmpl = pd.DataFrame({"candidate_id": df["candidate_id"]})
    for col in ["reviewer_id", "adjudication_status", "evidence_grade_final", "confidence", "rationale",
                "suspected_confounding", "ddi_specificity", "external_sources_checked", "notes", "review_date"]:
        tmpl[col] = ""
    tmpl.attrs = {}
    tmpl.to_csv(GS / "adjudication_template_v0.csv", index=False)
    (GS / "adjudication_template_v0_ALLOWED_VALUES.json").write_text(json.dumps({
        "adjudication_status": ["confirmed", "probable", "possible", "unsupported", "insufficient_evidence"],
        "evidence_grade_final": ["A", "B", "C", "D", "U"], "confidence": ["low", "medium", "high"]}, indent=2))

    # ---- summary report ----
    def vc(c):
        return df[c].value_counts(dropna=False).to_dict()
    R = ["# Evidence Packets v0 — Summary (INTERNAL; NOT a gold standard)\n",
         f"Generated **{len(df)}** internal evidence packets (one JSON per candidate) + "
         f"**{len(demo)}** demo-ready Markdown packets + an index + an adjudication template. "
         "Packaging only: no modeling, no adjudication, no grade changes, no external evidence.\n",
         f"- packets: `evidence_packets_v0/` ({len(df)} JSON)\n"
         f"- demo packets: `demo_evidence_packets_v0/` ({len(demo)} MD)\n"
         f"- index: `evidence_packet_index_v0.csv` (with recommended_review_order)\n"
         f"- template: `adjudication_template_v0.csv` (+ ALLOWED_VALUES.json)\n",
         "## Counts\n",
         f"- by candidate type: {vc('positive_negative_control_label')}\n"
         f"- by provisional grade: {vc('evidence_grade_initial')}\n"
         f"- by priority bucket: {vc('phase4_priority_bucket')}\n"
         f"- by representation category: {idx['representation_category'].value_counts().to_dict()}\n",
         "## Demo-ready packets\n",
         "\n".join(f"- {r['candidate_id']}: {r['drug_1_name']} + {r['drug_2_name']} → {r['side_effect_name']} "
                   f"({r['severity']}/{r['frequency_band']}, {r['evidence_grade_initial']})"
                   for _, r in demo.iterrows()),
         "\n## Recommended review order (logic)\n",
         "Order prioritizes: provisional_B → demo-ready → serious/severe/fatal + EXTREME → RQ6-supported → "
         "high Phase-4 priority → representation-diverse. First 10 in `evidence_packet_index_v0.csv`:\n",
         "\n".join(f"{int(r['recommended_review_order'])}. {r['candidate_id']} "
                   f"({r['candidate_type']}, {r['evidence_grade_initial']}, {r['frequency_band']}, "
                   f"rq6={r['has_rq6_signal']})" for _, r in idx.head(10).iterrows()),
         "\n## Limitations (explicit)\n",
         "- **Internal evidence only**; no external corroboration yet.\n"
         "- **No expert adjudication** yet (all `not_adjudicated`; grades provisional).\n"
         "- **Unsupported controls are NOT true negatives** (absence of report != true absence).\n"
         "- **Model score is NOT evidence** — uncalibrated prioritization context only.\n"
         "- ROR is null (not computed).\n",
         "## Next step\n",
         "Manual / external review using the packets + adjudication template (dual reviewers per the spec). "
         "No external scraping until explicitly approved.\n"]
    (GS / "evidence_packets_v0_report.md").write_text("\n".join(R), encoding="utf-8")

    print(f"packets: {len(df)} JSON + {len(demo)} demo MD")
    print(f"by type: {vc('positive_negative_control_label')}")
    print(f"index -> evidence_packet_index_v0.csv ; template -> adjudication_template_v0.csv")
    print("first 5 review order:", idx["candidate_id"].head(5).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
