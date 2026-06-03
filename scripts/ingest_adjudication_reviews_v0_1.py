#!/usr/bin/env python
"""Ingest + QC + agreement harness for reviewer-filled adjudication forms (TOOLING ONLY).

Validates and merges HUMAN reviewer decisions. It does NOT adjudicate: it never sets a final
label from evidence/model. A consensus label is produced ONLY where two reviewers agree EXACTLY
on adjudication_status AND evidence_grade_final, and even then only via merge_consensus_labels(),
which is a disabled/dry-run placeholder until real forms + QC + decisions exist.

Run:
  python scripts/ingest_adjudication_reviews_v0_1.py --reviewer1 r1.csv --reviewer2 r2.csv [--senior s.csv] [--outdir DIR]
  python scripts/ingest_adjudication_reviews_v0_1.py --smoke      # synthetic self-test
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
QUEUE = GS / "review_queue_v0_1.csv"
OUTDIR = GS / "adjudication_ingestion"

ALLOWED = {
    "adjudication_status": ["confirmed", "probable", "possible", "unsupported", "insufficient_evidence"],
    "evidence_grade_final": ["A", "B", "C", "D", "U"],
    "confidence": ["low", "medium", "high"],
    "ddi_specificity": ["definite", "probable", "possible", "unlikely", "unclear"],
    "confounding_risk": ["low", "medium", "high"],
}
REQUIRED = ["candidate_id", "reviewer_id", "adjudication_status", "evidence_grade_final",
            "confidence", "ddi_specificity", "confounding_risk", "review_date"]
RATIONALE_REQUIRED_FOR = {"confirmed", "probable", "unsupported"}
POSITIVE_DIR = {"confirmed", "probable"}
NEGATIVE_DIR = {"unsupported", "insufficient_evidence"}


def valid_candidate_ids():
    if QUEUE.exists():
        return set(pd.read_csv(QUEUE, dtype=str)["candidate_id"])
    return set()


def validate(df: pd.DataFrame, role: str, valid_ids: set):
    """Return (clean_df of valid rows, list of error dicts). NO labels inferred."""
    errors = []
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    seen = set()
    keep = []
    for i, r in df.iterrows():
        cid = str(r.get("candidate_id", "")).strip()
        ok = True
        def err(field, problem):
            nonlocal ok; ok = False
            errors.append({"reviewer": role, "candidate_id": cid, "field": field, "problem": problem})
        if not cid:
            err("candidate_id", "missing"); continue
        if valid_ids and cid not in valid_ids:
            err("candidate_id", "not in review_queue_v0_1")
        if cid in seen:
            err("candidate_id", "duplicate row for this reviewer")
        seen.add(cid)
        for f in REQUIRED:
            if not str(r.get(f, "")).strip():
                err(f, "required field empty")
        for f, allowed in ALLOWED.items():
            v = str(r.get(f, "")).strip()
            if v and v not in allowed:
                err(f, f"invalid value '{v}' (allowed: {allowed})")
        if str(r.get("adjudication_status", "")).strip() in RATIONALE_REQUIRED_FOR and not str(r.get("rationale", "")).strip():
            err("rationale", "rationale required for confirmed/probable/unsupported")
        if ok:
            keep.append(i)
    clean = df.loc[keep].copy()
    clean["reviewer_role"] = role
    return clean, errors


def agreement(r1: pd.DataFrame, r2: pd.DataFrame):
    j = r1.merge(r2, on="candidate_id", suffixes=("_1", "_2"))
    rows = []
    for _, r in j.iterrows():
        s1, s2 = r["adjudication_status_1"], r["adjudication_status_2"]
        g1, g2 = r["evidence_grade_final_1"], r["evidence_grade_final_2"]
        c1, c2 = r["confounding_risk_1"], r["confounding_risk_2"]
        status_ag = s1 == s2; grade_ag = g1 == g2
        strong_conf_diff = {c1, c2} == {"low", "high"}
        insufficient = "insufficient_evidence" in (s1, s2)
        material = (s1 in POSITIVE_DIR and s2 in NEGATIVE_DIR) or (s2 in POSITIVE_DIR and s1 in NEGATIVE_DIR)
        requires_consensus = (not (status_ag and grade_ag)) or insufficient or strong_conf_diff
        requires_third = bool(material or (not status_ag and insufficient))
        reasons = []
        if not status_ag:
            reasons.append(f"status {s1} vs {s2}")
        if not grade_ag:
            reasons.append(f"grade {g1} vs {g2}")
        if insufficient and not status_ag:
            reasons.append("one reviewer: insufficient_evidence")
        if strong_conf_diff:
            reasons.append(f"confounding_risk {c1} vs {c2}")
        rows.append({"candidate_id": r["candidate_id"], "reviewer_1_status": s1, "reviewer_2_status": s2,
                     "reviewer_1_grade": g1, "reviewer_2_grade": g2,
                     "status_agreement": status_ag, "grade_agreement": grade_ag,
                     "confidence_agreement": r["confidence_1"] == r["confidence_2"],
                     "ddi_specificity_agreement": r["ddi_specificity_1"] == r["ddi_specificity_2"],
                     "confounding_risk_agreement": c1 == c2,
                     "requires_consensus": requires_consensus, "requires_third_review": requires_third,
                     "disagreement_reason": "; ".join(reasons),
                     # a candidate is 'mergeable' ONLY on exact status+grade agreement (still not written here)
                     "exact_agreement_mergeable": bool(status_ag and grade_ag and not insufficient)})
    return pd.DataFrame(rows)


def merge_consensus_labels(reviewer1_path=None, reviewer2_path=None, senior_path=None,
                           qc_passed=False, agreement_df=None, decisions_provided=False, force=False):
    """DISABLED / DRY-RUN placeholder. Refuses to write any gold-standard label unless ALL hold:
    two reviewer forms exist, QC passed, agreement computed, and consensus/third-review decisions
    are provided for every non-exact-agreement candidate. Returns a status dict; writes NOTHING here."""
    reasons = []
    if not (reviewer1_path and Path(reviewer1_path).exists() and reviewer2_path and Path(reviewer2_path).exists()):
        reasons.append("two reviewer-filled forms do not both exist")
    if not qc_passed:
        reasons.append("QC has not passed")
    if agreement_df is None or len(agreement_df) == 0:
        reasons.append("agreement not computed")
    if agreement_df is not None and len(agreement_df):
        unresolved = int(agreement_df["requires_consensus"].sum())
        if unresolved and not decisions_provided:
            reasons.append(f"{unresolved} candidate(s) require consensus/third-review decisions not yet provided")
    if reasons and not force:
        return {"merged": False, "wrote_gold_standard": False,
                "reason": "merge refused: " + "; ".join(reasons),
                "note": "This placeholder NEVER infers labels from evidence/model; it only merges human "
                        "decisions once the above are satisfied. Final gold-standard is produced by a future, "
                        "explicitly-enabled run after real reviews + consensus exist."}
    return {"merged": False, "wrote_gold_standard": False,
            "reason": "preconditions met but writing is intentionally not enabled in v0.1 (tooling only)",
            "would_merge_exact_agreement": int(agreement_df["exact_agreement_mergeable"].sum()) if agreement_df is not None else 0}


def run(reviewer1, reviewer2, senior, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    vids = valid_candidate_ids()
    r1raw = pd.read_csv(reviewer1, dtype=str).fillna(""); r2raw = pd.read_csv(reviewer2, dtype=str).fillna("")
    r1, e1 = validate(r1raw, "reviewer_1", vids); r2, e2 = validate(r2raw, "reviewer_2", vids)
    errors = e1 + e2
    pd.DataFrame(errors).to_csv(outdir / "adjudication_validation_errors.csv", index=False)

    ag = agreement(r1, r2) if (len(r1) and len(r2)) else pd.DataFrame()
    if len(ag):
        ag.to_csv(outdir / "adjudication_agreement_v0_1.csv", index=False)
        consensus = ag[ag["requires_consensus"]].copy()
        consensus.to_csv(outdir / "consensus_queue_v0_1.csv", index=False)
    else:
        consensus = pd.DataFrame()

    only1 = set(r1["candidate_id"]) - set(r2["candidate_id"])
    only2 = set(r2["candidate_id"]) - set(r1["candidate_id"])
    incomplete = sorted({er["candidate_id"] for er in errors})
    ready = int((ag["exact_agreement_mergeable"].sum()) if len(ag) else 0)

    qc = ["# Adjudication Ingestion QC Report\n",
          "Tooling only. No labels inferred from evidence/model. Consensus labels require EXACT human "
          "agreement on status + grade and are produced only by the (disabled) merge step.\n",
          f"- reviewed by reviewer_1 (valid rows): {len(r1)} (raw {len(r1raw)})\n"
          f"- reviewed by reviewer_2 (valid rows): {len(r2)} (raw {len(r2raw)})\n"
          f"- missing in reviewer_2 (only reviewer_1): {len(only1)} {sorted(only1)[:10]}\n"
          f"- missing in reviewer_1 (only reviewer_2): {len(only2)} {sorted(only2)[:10]}\n"
          f"- invalid values / incomplete rows: {len(errors)} (see adjudication_validation_errors.csv)\n"
          f"- candidates needing correction before merge: {len(incomplete)} {incomplete[:10]}\n"
          f"- candidates ready for agreement analysis (both valid): {len(ag)}\n"
          f"- candidates with EXACT status+grade agreement (mergeable, pending merge step): {ready}\n"
          f"- candidates routed to consensus_queue: {len(consensus)}\n",
          "## Senior/third reviewer\n",
          f"- senior form provided: {bool(senior)}\n",
          "## Guardrails\n- No final labels written. Disagreements/insufficient -> consensus_queue. "
          "merge_consensus_labels() is disabled until QC passes + decisions exist.\n"]
    (outdir / "adjudication_qc_report.md").write_text("\n".join(qc), encoding="utf-8")

    qc_passed = (len(errors) == 0 and len(ag) > 0 and len(only1) == 0 and len(only2) == 0)
    merge_status = merge_consensus_labels(reviewer1, reviewer2, senior, qc_passed=qc_passed,
                                          agreement_df=ag if len(ag) else None,
                                          decisions_provided=False)
    (outdir / "merge_status.json").write_text(json.dumps(merge_status, indent=2))
    print(f"validated r1={len(r1)} r2={len(r2)} | errors={len(errors)} | agreement={len(ag)} "
          f"| consensus_queue={len(consensus)} | exact_mergeable={ready}")
    print(f"merge: {merge_status['merged']} ({merge_status['reason'][:80]})")
    return {"r1": len(r1), "r2": len(r2), "errors": len(errors), "agreement": len(ag),
            "consensus": len(consensus), "mergeable": ready, "merge": merge_status, "outdir": str(outdir)}


def smoke():
    """Synthetic self-test: valid pass, invalid fail, disagreement->consensus, agreement detected,
    NO final labels. Uses real queue candidate_ids where available + 1 fake id to test rejection."""
    sm = OUTDIR / "smoke_test"; sm.mkdir(parents=True, exist_ok=True)
    ids = list(valid_candidate_ids())
    real = ids[:4] if len(ids) >= 4 else ["CAND-0001", "CAND-0002", "CAND-0003", "CAND-0004"]
    c1, c2, c3, c4 = real[:4]; c5 = "FAKE-9999"   # c5 not in queue -> must be rejected
    base = dict(reviewer_id="rev_A", review_round="1", confidence="medium", ddi_specificity="possible",
                confounding_risk="low", evidence_sources_used="faers;label", review_date="2026-06-03",
                reviewer_notes="")
    r1 = pd.DataFrame([
        {**base, "candidate_id": c1, "adjudication_status": "confirmed", "evidence_grade_final": "A", "rationale": "label + case report"},
        {**base, "candidate_id": c2, "adjudication_status": "probable", "evidence_grade_final": "B", "rationale": "faers signal + plausible"},
        {**base, "candidate_id": c3, "adjudication_status": "possible", "evidence_grade_final": "C", "rationale": "weak"},
        {**base, "candidate_id": c4, "adjudication_status": "confirmed", "evidence_grade_final": "A", "rationale": "ok"},
    ])
    b2 = {**base, "reviewer_id": "rev_B"}
    r2 = pd.DataFrame([
        {**b2, "candidate_id": c1, "adjudication_status": "confirmed", "evidence_grade_final": "A", "rationale": "agree"},      # exact agreement
        {**b2, "candidate_id": c2, "adjudication_status": "unsupported", "evidence_grade_final": "D", "rationale": "disagree"},  # material disagreement
        {**b2, "candidate_id": c3, "adjudication_status": "insufficient_evidence", "evidence_grade_final": "U", "rationale": ""},# insufficient -> consensus
        {**b2, "candidate_id": c4, "adjudication_status": "maybe", "evidence_grade_final": "A", "rationale": "x"},               # INVALID value
        {**b2, "candidate_id": c5, "adjudication_status": "confirmed", "evidence_grade_final": "A", "rationale": ""},            # not-in-queue + empty rationale
    ])
    r1.to_csv(sm / "reviewer_1_completed_form.csv", index=False)
    r2.to_csv(sm / "reviewer_2_completed_form.csv", index=False)
    out = sm / "output"
    res = run(sm / "reviewer_1_completed_form.csv", sm / "reviewer_2_completed_form.csv", None, out)
    ag = pd.read_csv(out / "adjudication_agreement_v0_1.csv") if (out / "adjudication_agreement_v0_1.csv").exists() else pd.DataFrame()
    cq = pd.read_csv(out / "consensus_queue_v0_1.csv") if (out / "consensus_queue_v0_1.csv").exists() else pd.DataFrame()
    errs = pd.read_csv(out / "adjudication_validation_errors.csv")
    checks = {
        "valid_rows_pass (r1=4)": res["r1"] == 4,
        "invalid_value_caught (c4 'maybe')": ((errs["candidate_id"] == c4) & (errs["field"] == "adjudication_status")).any(),
        "not_in_queue_caught (c5)": ((errs["candidate_id"] == c5) & (errs["field"] == "candidate_id")).any(),
        "empty_rationale_caught (c5)": ((errs["candidate_id"] == c5) & (errs["field"] == "rationale")).any(),
        "exact_agreement_detected (c1)": (len(ag) and bool(ag[ag.candidate_id == c1]["exact_agreement_mergeable"].iloc[0])),
        "disagreement_in_consensus_queue (c2)": (len(cq) and (cq["candidate_id"] == c2).any()),
        "insufficient_in_consensus_queue (c3)": (len(cq) and (cq["candidate_id"] == c3).any()),
        "no_final_labels_written": not res["merge"]["merged"] and not res["merge"]["wrote_gold_standard"],
        "no_gold_standard_file": not (out / "gold_standard_labels.csv").exists(),
    }
    (sm / "smoke_test_result.json").write_text(json.dumps({k: bool(v) for k, v in checks.items()}, indent=2))
    print("\n=== SMOKE TEST ===")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    ok = all(checks.values())
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewer1"); ap.add_argument("--reviewer2"); ap.add_argument("--senior")
    ap.add_argument("--outdir", default=str(OUTDIR)); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if not (a.reviewer1 and a.reviewer2):
        print("provide --reviewer1 and --reviewer2 (real reviewer-filled forms), or --smoke"); return 1
    run(Path(a.reviewer1), Path(a.reviewer2), a.senior, Path(a.outdir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
