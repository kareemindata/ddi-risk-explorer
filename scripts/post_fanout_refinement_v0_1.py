#!/usr/bin/env python
"""Post-fan-out candidate-pool refinement v0.1 (triage only; NOT adjudication).

Reads the committed v0 candidate pool + external_evidence_summary_v0 and produces a refined
triage pool v0.1: a malignancy/indication-confounding audit for provisional positives, a
control-purity reclassification for unsupported controls that carry external FAERS evidence,
a revised pool (v0 preserved), and a review queue. NO modeling, NO scraping, NO adjudication,
NO grade upgrades, NO candidate deleted. Flags + routes only; humans still adjudicate.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
POOL = GS / "serious_rare_candidate_pool_v0.csv"
EXT = GS / "external_evidence_summary_v0.csv"

MALIGNANCY = ("cancer", "carcinoma", "lymphoma", "sarcoma", "neoplasm", "leukaemia", "leukemia",
              "melanoma", "metasta", "tumour", "tumor", "malignant", "blastoma", "myeloma", "adenocarcinoma")
ONCOLOGY_DRUG = ("doxorubicin", "daunorubicin", "rubicin", "rituximab", "methotrexate", "cisplatin",
                 "carboplatin", "platin", "cyclophosphamide", "vincristine", "vinblastine", "etoposide",
                 "paclitaxel", "docetaxel", "fluorouracil", "gemcitabine", "imatinib", "tinib",
                 "bevacizumab", "trastuzumab", "cetuximab", "bortezomib", "lenalidomide", "tamoxifen",
                 "anastrozole", "letrozole", "mercaptopurine", "cytarabine", "ifosfamide", "mustine",
                 "pegfilgrastim", "filgrastim", "mab")
SUPPORTIVE = ("vitamin", "calcium", "folic", "folate", "magnesium", "potassium", "levothyroxine",
              "cholecalciferol", "ergocalciferol", "ferrous", "ferric", "iron", "zinc", "ondansetron",
              "granisetron", "epoetin", "darbepoetin", "leucovorin", "mesna", "allopurinol", "prednisone",
              "dexamethasone", "thyroxine")
SERIOUS = ("serious", "severe", "fatal")


def _any(s, kws):
    s = str(s).lower()
    return any(k in s for k in kws)


def main() -> int:
    pool = pd.read_csv(POOL, dtype=str)
    ext = pd.read_csv(EXT)
    ext["faers_coreport"] = pd.to_numeric(ext["faers_coreport"], errors="coerce").fillna(0)
    ext["faers_prr"] = pd.to_numeric(ext["faers_prr"], errors="coerce")
    ext["faers_ror"] = pd.to_numeric(ext["faers_ror"], errors="coerce")
    ext["faers_pair"] = pd.to_numeric(ext.get("faers_pair", 0), errors="coerce").fillna(0)
    ext["pubmed_count"] = pd.to_numeric(ext["pubmed_count"], errors="coerce").fillna(0)
    ext["faers_signal"] = ext["faers_signal"].astype(str).str.lower() == "true"
    ext["label_mention"] = ext["label_mention"].astype(str).str.lower() == "true"
    e = ext.set_index("candidate_id")
    df = pool.merge(ext[["candidate_id", "faers_coreport", "faers_pair", "faers_prr", "faers_ror",
                         "faers_signal", "label_mention", "pubmed_count", "external_corroboration_status"]],
                    on="candidate_id", how="left")

    def flags(r):
        se, d1, d2 = r["side_effect_name"], r["drug_1_name"], r["drug_2_name"]
        mal = _any(se, MALIGNANCY)
        onc = mal or _any(d1, ONCOLOGY_DRUG) or _any(d2, ONCOLOGY_DRUG)
        sup = _any(d1, SUPPORTIVE) or _any(d2, SUPPORTIVE)
        confound = bool(mal and (onc or sup))
        ext_pres = str(r["external_corroboration_status"]) == "external_corroboration_found"
        faers = bool(r["faers_signal"])
        lpp = bool(r["label_mention"]) or float(r["pubmed_count"] or 0) > 0
        return mal, onc, sup, confound, ext_pres, faers, lpp

    # ---------- 1. malignancy / indication-confounding audit (provisional positives) ----------
    pos = df[df["positive_negative_control_label"] == "candidate_positive_unverified"].copy()
    audit = []
    for _, r in pos.iterrows():
        mal, onc, sup, confound, ext_pres, faers, lpp = flags(r)
        if not confound and (faers or lpp):
            rec = "keep_for_adjudication"
        elif not confound and not ext_pres:
            rec = "move_to_uncertain_review_bucket"
        elif confound and (faers or lpp):
            rec = "keep_but_flag_confounding"
        else:  # confound and no external support
            rec = "deprioritize_for_v0_positive_set"
        audit.append({"candidate_id": r["candidate_id"], "drug_1_name": r["drug_1_name"], "drug_2_name": r["drug_2_name"],
                      "side_effect_name": r["side_effect_name"], "severity": r["severity"], "frequency_band": r["frequency_band"],
                      "evidence_grade_initial": r["evidence_grade_initial"],
                      "malignancy_event_flag": mal, "oncology_context_flag": onc,
                      "supplement_or_supportive_care_drug_flag": sup, "plausible_indication_confounding": confound,
                      "external_corroboration_present": ext_pres, "faers_signal_present": faers,
                      "label_or_pubmed_support_present": lpp, "faers_prr": r["faers_prr"], "recommendation": rec})
    audit = pd.DataFrame(audit)
    audit.to_csv(GS / "malignancy_confounding_audit_v0.csv", index=False)

    # ---------- 2. control-purity reclassification (unsupported controls w/ FAERS evidence) ----------
    uc = df[(df["positive_negative_control_label"] == "unsupported_control") & (df["faers_signal"])].copy()
    creclass = []
    for _, r in uc.iterrows():
        mal, onc, sup, confound, ext_pres, faers, lpp = flags(r)
        if not confound and lpp:
            bucket = "move_to_candidate_for_adjudication"   # looks like a real candidate, mislabeled as control
        elif confound:
            bucket = "move_to_uncertain_control"            # signal but likely confounded -> not clean, not positive
        else:
            bucket = "move_to_uncertain_control"            # signal w/o label/pubmed support -> uncertain
        creclass.append({"candidate_id": r["candidate_id"], "original_label": "unsupported_control",
                         "drug_1_name": r["drug_1_name"], "drug_2_name": r["drug_2_name"], "side_effect_name": r["side_effect_name"],
                         "external_faers_signal_present": True, "prr": r["faers_prr"], "ror": r["faers_ror"],
                         "faers_coreport_count": int(r["faers_coreport"]), "faers_pair_count": int(r["faers_pair"]),
                         "label_or_pubmed_support": lpp, "plausible_indication_confounding": confound,
                         "recommended_new_bucket": bucket})
    creclass = pd.DataFrame(creclass)
    creclass.to_csv(GS / "control_purity_reclassification_v0.csv", index=False)
    reclass_map = dict(zip(creclass["candidate_id"], creclass["recommended_new_bucket"])) if len(creclass) else {}
    audit_rec = dict(zip(audit["candidate_id"], audit["recommendation"]))
    confound_map = dict(zip(audit["candidate_id"], audit["plausible_indication_confounding"]))

    # ---------- 3. revised pool v0.1 (all rows preserved + new fields) ----------
    def revise(r):
        cid = r["candidate_id"]; typ = r["positive_negative_control_label"]
        conf = bool(confound_map.get(cid, False)); purity = cid in reclass_map
        rev_type, reason, bucket, prio = typ, "unchanged", "other", 5
        if typ == "candidate_positive_unverified":
            rec = audit_rec.get(cid)
            if rec == "keep_for_adjudication":
                rev_type, bucket, prio, reason = "positive_clean", "A_strong_positive", 1, "clean + external support"
            elif rec == "keep_but_flag_confounding":
                rev_type, bucket, prio, reason = "positive_confounding_flagged", "B_uncertainty_confounding", 2, "malignancy/indication confounding risk; external signal likely confounded"
            elif rec == "deprioritize_for_v0_positive_set":
                rev_type, bucket, prio, reason = "uncertain_positive", "B_uncertainty_confounding", 2, "confounding-risk + no external support"
            else:  # move_to_uncertain_review_bucket
                rev_type, bucket, prio, reason = "uncertain_positive", "B_uncertainty_confounding", 2, "internal-only signal, no external corroboration"
        elif purity:
            nb = reclass_map[cid]
            rev_type = "candidate_from_control" if nb == "move_to_candidate_for_adjudication" else "uncertain_control"
            bucket, prio = "C_control_purity", 3
            reason = "unsupported control carries an external FAERS signal -> not a clean control"
        elif typ == "unsupported_control":
            rev_type, bucket, prio, reason = "unsupported_control", "C_control_purity", 4, "control with no external FAERS signal (still NOT a true negative)"
        elif typ == "hard_negative_candidate":
            rev_type, bucket, prio, reason = "hard_negative_candidate", "C_control_purity", 4, "hard negative"
        elif typ == "common_control":
            rev_type, bucket, prio, reason = "common_control", "other", 5, "common-label workload control"
        if str(r.get("demo_ready", "")).lower() == "true":
            bucket = "D_demo"; prio = min(prio, 4) if bucket == "D_demo" else prio
        return pd.Series({"confounding_flag": conf, "control_purity_flag": purity,
                          "adjudication_priority_v0_1": prio, "recommended_review_bucket": bucket,
                          "original_candidate_type": typ, "revised_candidate_type": rev_type,
                          "revision_reason": reason, "revision_version": "v0.1"})

    rev = df.join(df.apply(revise, axis=1))
    rev.to_csv(GS / "serious_rare_candidate_pool_v0_1.csv", index=False)
    summary = {
        "revision_version": "v0.1", "NOT_a_gold_standard": True, "NOT_adjudication": True,
        "n_candidates": len(rev), "preserves_v0": True,
        "by_original_candidate_type": rev["original_candidate_type"].value_counts().to_dict(),
        "by_revised_candidate_type": rev["revised_candidate_type"].value_counts().to_dict(),
        "by_review_bucket": rev["recommended_review_bucket"].value_counts().to_dict(),
        "by_evidence_grade": rev["evidence_grade_initial"].value_counts().to_dict(),
        "positives_flagged_confounding": int(audit["plausible_indication_confounding"].sum()),
        "positives_kept_clean": int((audit["recommendation"] == "keep_for_adjudication").sum()),
        "positives_to_uncertain_or_deprioritized": int(audit["recommendation"].isin(
            ["move_to_uncertain_review_bucket", "deprioritize_for_v0_positive_set", "keep_but_flag_confounding"]).sum()),
        "unsupported_controls_reclassified": int(len(creclass)),
        "controls_to_candidate_for_adjudication": int((creclass["recommended_new_bucket"] == "move_to_candidate_for_adjudication").sum()) if len(creclass) else 0,
    }
    (GS / "serious_rare_candidate_pool_v0_1_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---------- 4. review queue v0.1 ----------
    q = rev[["candidate_id", "drug_1_name", "drug_2_name", "side_effect_name", "severity", "frequency_band",
             "evidence_grade_initial", "rq6_signal_available", "faers_signal", "label_mention", "pubmed_count",
             "confounding_flag", "control_purity_flag", "recommended_review_bucket", "revised_candidate_type",
             "adjudication_priority_v0_1", "revision_reason"]].copy()
    q = q.sort_values(["adjudication_priority_v0_1", "rq6_signal_available", "faers_signal"], ascending=[True, False, False])
    q["review_order"] = range(1, len(q) + 1)
    q.to_csv(GS / "review_queue_v0_1.csv", index=False)

    # ---------- 5. report ----------
    def ex(cond, df_=audit, cols=("candidate_id", "drug_1_name", "drug_2_name", "side_effect_name", "recommendation"), n=3):
        s = df_[cond].head(n)
        return [" | ".join(str(x.__getattribute__(c)) for c in cols) for x in s.itertuples()] or ["(none)"]
    g = "## Guardrails\n- This is NOT adjudication. NOT a gold standard yet.\n- External evidence is NOT proof; FAERS disproportionality is NOT causality.\n- Unsupported controls are NOT true negatives.\n- Malignancy flags are CONFOUNDING-RISK flags, not falsification.\n- No candidate deleted, none upgraded to confirmed/probable by code. Human/expert review still required.\n"
    R = ["# Post-Fan-Out Candidate-Pool Refinement v0.1 (triage; NOT adjudication)\n", g,
         "## Original v0 pool counts\n", f"- {rev['original_candidate_type'].value_counts().to_dict()}\n",
         "## Malignancy / indication-confounding audit (provisional positives)\n",
         f"- positives audited: {len(audit)}\n"
         f"- flagged plausible indication confounding: {int(audit['plausible_indication_confounding'].sum())}\n"
         f"- kept clean (keep_for_adjudication): {int((audit['recommendation']=='keep_for_adjudication').sum())}\n"
         f"- keep_but_flag_confounding: {int((audit['recommendation']=='keep_but_flag_confounding').sum())}\n"
         f"- deprioritize_for_v0_positive_set: {int((audit['recommendation']=='deprioritize_for_v0_positive_set').sum())}\n"
         f"- move_to_uncertain_review_bucket: {int((audit['recommendation']=='move_to_uncertain_review_bucket').sum())}\n",
         "## Control-purity reclassification (unsupported controls w/ FAERS signal)\n",
         f"- reclassified: {len(creclass)} of 200 unsupported controls\n"
         f"- move_to_candidate_for_adjudication: {int((creclass['recommended_new_bucket']=='move_to_candidate_for_adjudication').sum()) if len(creclass) else 0}\n"
         f"- move_to_uncertain_control: {int((creclass['recommended_new_bucket']=='move_to_uncertain_control').sum()) if len(creclass) else 0}\n",
         "## Updated counts\n",
         f"- by revised_candidate_type: {rev['revised_candidate_type'].value_counts().to_dict()}\n"
         f"- by evidence grade (UNCHANGED): {rev['evidence_grade_initial'].value_counts().to_dict()}\n"
         f"- by review bucket: {rev['recommended_review_bucket'].value_counts().to_dict()}\n",
         "## Examples\n",
         "**Strong positive candidate (clean):** " + "; ".join(ex((audit["recommendation"] == "keep_for_adjudication"))) + "\n",
         "**Likely confounded malignancy candidate:** " + "; ".join(ex((audit["plausible_indication_confounding"]) & (audit["faers_signal_present"]))) + "\n",
         "**Unsupported control w/ unexpected FAERS evidence:** " + "; ".join(
             (creclass.head(3).apply(lambda x: f"{x['candidate_id']} | {x['drug_1_name']}+{x['drug_2_name']} -> {x['side_effect_name']} (PRR {x['prr']}) -> {x['recommended_new_bucket']}", axis=1).tolist()) if len(creclass) else ["(none)"]) + "\n",
         "**Clean control retained (no external signal):** " + "; ".join(
             rev[(rev["revised_candidate_type"] == "unsupported_control")].head(3).apply(
                 lambda x: f"{x['candidate_id']} | {x['drug_1_name']}+{x['drug_2_name']} -> {x['side_effect_name']}", axis=1).tolist() or ["(none)"]) + "\n",
         "## Files\n- malignancy_confounding_audit_v0.csv/_report.md\n- control_purity_reclassification_v0.csv/_report.md\n"
         "- serious_rare_candidate_pool_v0_1.csv (+ summary.json) — v0 PRESERVED\n- review_queue_v0_1.csv\n",
         "## Next step\n- Human dual-reviewer adjudication on review_queue_v0_1 (priority A->D), using the evidence packets + adjudication template. No grade changes by code.\n"]
    (GS / "post_fanout_refinement_v0_1_report.md").write_text("\n".join(R), encoding="utf-8")

    # sub-reports for deliverables 1 & 2
    (GS / "malignancy_confounding_audit_v0_report.md").write_text("\n".join([
        "# Malignancy / Indication-Confounding Audit v0 (positives)\n", g,
        f"- positives: {len(audit)} | flagged confounding: {int(audit['plausible_indication_confounding'].sum())} | "
        f"kept clean: {int((audit['recommendation']=='keep_for_adjudication').sum())}\n",
        "## Recommendation counts\n", f"{audit['recommendation'].value_counts().to_dict()}\n",
        "## Top flagged (malignancy + FAERS signal -> likely confounded, NOT falsified)\n",
        "\n".join("- " + e for e in ex((audit["plausible_indication_confounding"]) & (audit["faers_signal_present"]),
                                       cols=("candidate_id", "drug_1_name", "drug_2_name", "side_effect_name", "faers_prr", "recommendation"), n=10))]),
        encoding="utf-8")
    (GS / "control_purity_reclassification_v0_report.md").write_text("\n".join([
        "# Control-Purity Reclassification v0\n", g,
        f"- {len(creclass)} of 200 unsupported_control candidates carry an external FAERS PRR>=2 signal -> NOT clean controls.\n",
        "## Recommended buckets\n", f"{creclass['recommended_new_bucket'].value_counts().to_dict() if len(creclass) else {}}\n",
        "## All reclassified\n",
        "\n".join("- " + f"{r.candidate_id} | {r.drug_1_name}+{r.drug_2_name} -> {r.side_effect_name} | PRR {r.prr} | {r.recommended_new_bucket}"
                  for r in creclass.itertuples()) if len(creclass) else "(none)"]),
        encoding="utf-8")

    print("=== refinement v0.1 ===")
    print(f"positives: {len(audit)} | flagged confounding: {int(audit['plausible_indication_confounding'].sum())} | "
          f"clean: {int((audit['recommendation']=='keep_for_adjudication').sum())}")
    print(f"controls reclassified: {len(creclass)} ({creclass['recommended_new_bucket'].value_counts().to_dict() if len(creclass) else {}})")
    print(f"revised types: {rev['revised_candidate_type'].value_counts().to_dict()}")
    print(f"review buckets: {rev['recommended_review_bucket'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
