"""Curated demo cases for DDI Risk Explorer (INDUSTRY demo — PV evidence review).

Product claim: AI-assisted pharmacovigilance evidence review and DDI risk triage. NOT a validated
clinical decision system. The 10 cases load from the committed industry_demo_set_v0.json (built by
scripts/build_industry_demo_v0.py from committed artifacts). Falls back to a small static set.
"""
from __future__ import annotations
import json
from pathlib import Path

PRODUCT_CLAIM = "AI-assisted pharmacovigilance evidence review and DDI risk triage"
NOT_CLAIMED = "validated clinical decision system / diagnosis / treatment advice / calibrated probability"

_FALLBACK = [
    {"drug_1": "Aspirin", "drug_2": "Omeprazole", "case_type": "corroborated_serious_rare",
     "illustrates": "ranked serious-rare risk with converging evidence",
     "explain_note": "Strong candidate for PV review; verify label/literature before clinical interpretation."},
    {"drug_1": "Doxorubicin", "drug_2": "rituximab", "case_type": "flagged_indication_confounding",
     "illustrates": "high FAERS PRR flagged as likely indication confounding",
     "explain_note": "Do not escalate on PRR alone — likely shared indication, not a DDI."},
]


def _load():
    p = Path(__file__).resolve().parent / "industry_demo_set_v0.json"
    if p.exists():
        try:
            cases = json.loads(p.read_text()).get("cases", [])
            out = []
            for c in cases:
                out.append({"drug_1": c["drug_1"], "drug_2": c["drug_2"], "case_type": c["kind"],
                            "illustrates": c["why_this_case_is_useful"][:160],
                            "explain_note": c["reviewer_takeaway"]})
            if out:
                return out
        except Exception:
            pass
    return _FALLBACK


DEMO_PAIRS = _load()
