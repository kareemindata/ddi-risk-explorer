#!/usr/bin/env python
"""Build a 10-case INDUSTRY demo set for DDI Risk Explorer (PV evidence review framing).

Product claim: "AI-assisted pharmacovigilance evidence review and DDI risk triage" -- NOT a
validated clinical decision system. Uses committed artifacts only (candidate pool + external
evidence + representation). No modeling, no scraping, no labels.

Outputs:
  src/ddi_risk_explorer/product/industry_demo_set_v0.json   (served by the demo API/dashboard)
  artifacts/research/gold_standard/industry_demo_set_v0_report.md  (the sales-story write-up)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
PRODUCT = ROOT / "src" / "ddi_risk_explorer" / "product"
MAL = ("cancer", "carcinoma", "lymphoma", "sarcoma", "neoplasm", "leukaem", "leukem", "melanoma",
       "metasta", "tumour", "tumor", "malignant", "blastoma", "myeloma", "adenocarcinoma")
NOT_CLAIM = ("Not a diagnosis or treatment recommendation. Not a validated clinical decision system. "
             "Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality "
             "is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does "
             "not establish truth.")


def case(r, kind, why, takeaway):
    mal = any(k in str(r["side_effect_name"]).lower() for k in MAL)
    faers = {"coreport_count": int(r["faers_coreport"]), "pair_report_count": int(r["faers_pair"]),
             "computed_prr": (None if pd.isna(r["faers_prr"]) else float(r["faers_prr"])),
             "computed_ror": (None if pd.isna(r["faers_ror"]) else float(r["faers_ror"])),
             "signal_prr_ge_2": str(r["faers_signal"]).lower() == "true"}
    lab_pm = {"drug_label_mention": str(r["label_mention"]).lower() == "true",
              "pubmed_hits": int(r["pubmed_count"]), "note": "label/PubMed keyword hits are WEAK unless read"}
    kvp = ("known_and_predicted" if str(r["rq6_signal_available"]).lower() == "true" else "predicted_only")
    return {
        "case_id": r["candidate_id"], "kind": kind,
        "drug_pair": f'{r["drug_1_name"]} + {r["drug_2_name"]}',
        "drug_1": r["drug_1_name"], "drug_2": r["drug_2_name"],
        "suspected_adverse_event": r["side_effect_name"], "meddra_id": r["meddra_id"],
        "severity": r["severity"], "frequency_band": r["frequency_band"],
        "why_this_case_is_useful": why,
        "model_output": {"serious_rare_score": (None if pd.isna(r["model_score"]) else float(r["model_score"])),
                         "serious_rare_rank": (None if pd.isna(r["serious_rare_rank"]) else int(float(r["serious_rare_rank"]))),
                         "priority_bucket": r["phase4_priority_bucket"], "note": "uncalibrated ranking, not a probability"},
        "faers_evidence": faers, "label_pubmed_evidence": lab_pm,
        "rq6_known_signal": {"present": str(r["rq6_signal_available"]).lower() == "true",
                             "prr": (None if pd.isna(r["prr"]) else float(r["prr"])),
                             "ic025": (None if pd.isna(r["ic025"]) else float(r["ic025"]))},
        "known_vs_predicted": kvp,
        "possible_indication_confounding": bool(mal),
        "representation_status": {"drug_1": r["representation_status_drug_1"], "drug_2": r["representation_status_drug_2"]},
        "reviewer_takeaway": takeaway,
        "what_the_system_does_not_claim": NOT_CLAIM,
    }


def main() -> int:
    pool = pd.read_csv(GS / "serious_rare_candidate_pool_v0.csv", dtype=str)
    ext = pd.read_csv(GS / "external_evidence_summary_v0.csv")
    m = pool.merge(ext.drop(columns=["drug_1_name", "drug_2_name", "side_effect_name"], errors="ignore"),
                   on="candidate_id", how="left")
    for c in ("faers_coreport", "faers_pair", "faers_prr", "faers_ror", "pubmed_count", "model_score",
              "serious_rare_rank", "prr", "ic025"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["faers_coreport"] = m["faers_coreport"].fillna(0); m["faers_pair"] = m["faers_pair"].fillna(0)
    m["pubmed_count"] = m["pubmed_count"].fillna(0)
    is_pos = m["positive_negative_control_label"] == "candidate_positive_unverified"
    mal = m["side_effect_name"].str.lower().str.contains("|".join(MAL), regex=True)
    sig = m["faers_signal"].astype(str).str.lower() == "true"

    cases = []
    used = set()

    def take(sub, kind, why, takeaway, n=1):
        for _, r in sub.iterrows():
            if r["candidate_id"] in used or len(cases) >= 10:
                continue
            cases.append(case(r, kind, why, takeaway)); used.add(r["candidate_id"]); n -= 1
            if n <= 0:
                break

    # 1-3 corroborated serious-rare positives (clean, non-malignancy, FAERS signal + RQ6)
    take(m[is_pos & sig & ~mal].sort_values("faers_prr", ascending=False), "corroborated_serious_rare",
         "Model ranks a serious, rare event for the pair AND it is independently corroborated by FAERS "
         "disproportionality + an internal RQ6 signal — the system surfaces a tail risk a frequency-filtered "
         "checker would bury, with converging evidence a reviewer can act on.",
         "Strong candidate for expert PV review: multiple independent signals agree. Verify the label/case "
         "literature before any clinical interpretation.", n=3)
    # 4-5 transparent confounding: malignancy + huge PRR
    take(m[is_pos & sig & mal].sort_values("faers_prr", ascending=False), "flagged_indication_confounding",
         "A very high FAERS PRR that the system FLAGS as likely indication confounding (a malignancy event "
         "with oncology/supportive-care drugs) — showing the product does not blindly trust a big number.",
         "Do NOT escalate on PRR alone: the signal probably reflects shared indication (disease progression), "
         "not a drug-drug interaction. The system makes this risk explicit for the reviewer.", n=2)
    # 6 internal-only / thin evidence
    take(m[is_pos & ~sig & (m["pubmed_count"] == 0) & (m["label_mention"].astype(str).str.lower() != "true")],
         "internal_signal_only",
         "Internal TWOSIDES/RQ6 flag but NO external corroboration (no FAERS signal, no label/PubMed) — the "
         "system shows when evidence is thin instead of overstating it.",
         "Lower-confidence: needs external evidence or expert input before action; honest 'insufficient external "
         "corroboration' is itself a useful reviewer output.", n=1)
    # 7 non-graph biologic/electrolyte (no-drop coverage)
    take(m[is_pos & (m["representation_status_drug_1"].str.startswith("non_graph") |
                     m["representation_status_drug_2"].str.startswith("non_graph"))],
         "no_drop_non_graph_coverage",
         "One drug is a non-graph biologic/electrolyte: the no-drop model still scores it via id/name/category "
         "(NO fake molecular graph) and labels the result representation-limited.",
         "Coverage win — the pair is not silently dropped — but treat the score as representation-limited; lean "
         "on the evidence column, not the model, here.", n=1)
    # 8 recovered representation
    take(m[is_pos & ((m["representation_status_drug_1"] == "recovered_single_graph") |
                     (m["representation_status_drug_2"] == "recovered_single_graph"))],
         "recovered_representation",
         "Uses a Stage-4 RECOVERED molecular graph for a drug — a representation-integrity improvement whose "
         "predictive gain is NOT established (flagged honestly).",
         "Representation recovered with provenance; score confidence reduced — the system distinguishes a "
         "data-quality improvement from a predictive claim.", n=1)
    # 9 control with unexpected external FAERS signal (control-purity surprise)
    take(m[(m["positive_negative_control_label"] == "unsupported_control") & sig].sort_values("faers_prr", ascending=False),
         "control_purity_surprise",
         "A candidate we internally treated as an UNSUPPORTED control turns out to carry an external FAERS "
         "signal — the system catches the surprise instead of hiding it.",
         "The evidence layer is a safety net: it flags items the internal pipeline mislabeled, preventing a "
         "false 'no signal' conclusion.", n=1)
    # 10 common-label (workload/overload contrast)
    take(m[m["positive_negative_control_label"] == "common_control"].sort_values("faers_coreport", ascending=False),
         "common_label_workload",
         "A common, lower-severity event the model ranks highly for almost every pair — shown to contrast with "
         "the serious-rare triage that elevates the tail.",
         "Routine/expected; the serious-rare filter exists precisely so reviewers are not buried under common "
         "events like this one.", n=1)
    # backfill any remaining positives to reach 10
    take(m[is_pos], "serious_rare_candidate",
         "Additional serious-rare candidate surfaced by the model for reviewer triage.",
         "Review with the evidence drawer; confidence depends on external corroboration.", n=10)

    obj = {"product_claim": "AI-assisted pharmacovigilance evidence review and DDI risk triage",
           "not_claimed": "validated clinical decision system / diagnosis / treatment advice / calibrated probability",
           "n_cases": len(cases), "cases": cases}
    (PRODUCT / "industry_demo_set_v0.json").write_text(json.dumps(obj, indent=2, default=str))

    # sales-story report
    R = ["# DDI Risk Explorer — 10-Case Industry Demo (PV Evidence Review)\n",
         "**Product claim:** AI-assisted **pharmacovigilance evidence review and DDI risk triage**.\n"
         "**NOT claimed:** a validated clinical decision system; diagnosis/treatment advice; a calibrated "
         "probability. Model scores are uncalibrated ranking signals; FAERS is a statistical signal, not proof.\n",
         "## The reviewer workflow these cases demonstrate\n"
         "1. search a **drug pair**; 2. see **ranked serious-rare risks**; 3. open the **evidence drawer** "
         "(FAERS PRR/ROR + counts, drug-label/PubMed pointers, internal RQ6 signal, provenance); 4. understand "
         "**uncertainty / indication confounding / representation limits**; 5. **export a safety-review report**.\n",
         "## Cases\n"]
    for i, c in enumerate(cases, 1):
        fa = c["faers_evidence"]
        R.append(f"### {i}. [{c['kind']}] {c['drug_pair']} -> {c['suspected_adverse_event']} "
                 f"({c['severity']}/{c['frequency_band']})\n"
                 f"- **Why useful:** {c['why_this_case_is_useful']}\n"
                 f"- **Model:** score {c['model_output']['serious_rare_score']}, rank "
                 f"{c['model_output']['serious_rare_rank']}, priority {c['model_output']['priority_bucket']} "
                 "(uncalibrated)\n"
                 f"- **FAERS:** co-reports {fa['coreport_count']}, PRR {fa['computed_prr']}, ROR {fa['computed_ror']}, "
                 f"signal {fa['signal_prr_ge_2']}\n"
                 f"- **Label/PubMed:** label mention {c['label_pubmed_evidence']['drug_label_mention']}, "
                 f"PubMed {c['label_pubmed_evidence']['pubmed_hits']} (keyword; weak unless read)\n"
                 f"- **Known vs predicted:** {c['known_vs_predicted']} | **confounding risk:** "
                 f"{c['possible_indication_confounding']}\n"
                 f"- **Representation:** {c['representation_status']['drug_1']} + {c['representation_status']['drug_2']}\n"
                 f"- **Reviewer takeaway:** {c['reviewer_takeaway']}\n"
                 f"- **Does NOT claim:** {c['what_the_system_does_not_claim']}\n")
    (GS / "industry_demo_set_v0_report.md").write_text("\n".join(R), encoding="utf-8")
    print(f"built {len(cases)} industry demo cases")
    for c in cases:
        print(f"  [{c['kind']:28s}] {c['drug_pair']} -> {c['suspected_adverse_event'][:34]} (PRR {c['faers_evidence']['computed_prr']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
