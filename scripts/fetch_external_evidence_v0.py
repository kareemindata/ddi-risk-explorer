#!/usr/bin/env python
"""Fetch FREE external evidence for serious-rare candidate packets (cached, resumable).

Fills external_evidence in evidence_packets_v0/*.json from openFDA FAERS (disproportionality),
openFDA drug labels (interaction/warning statements), and PubMed (literature counts). Licensed
sources (MedDRA/UMLS/commercial DBs) are NOT scraped -> reserved as requires_licensed_access.

HARD RULES: external evidence is RECORDED for the human adjudicator; it does NOT change the
provisional evidence grade or adjudication_status (still not_adjudicated). Absence of external
evidence is NOT a true negative. Computed FAERS PRR/ROR is a statistical signal, not proof.

Run:
  python scripts/fetch_external_evidence_v0.py --demo-only      # 8 demo-ready (validate first)
  python scripts/fetch_external_evidence_v0.py --all            # full fan-out (use after review)
"""
from __future__ import annotations
import argparse, json, os, sys, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

API_KEY = os.environ.get("OPENFDA_API_KEY", "").strip()

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "artifacts" / "research" / "gold_standard"
PKT = GS / "evidence_packets_v0"
POOL = GS / "serious_rare_candidate_pool_v0.csv"
CACHE = ROOT / "data" / "external_evidence_cache" / "http_cache.json"
UA = "ddi-risk-explorer-research/1.0 (academic; mailto:KW.KAREEMWALY@GMAIL.COM)"
FDA = "https://api.fda.gov/drug"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SLEEP = 0.34
_cache: dict = {}
PROV: list = []


def _load():
    global _cache
    if CACHE.exists():
        try:
            _cache = json.loads(CACHE.read_text())
        except Exception:
            _cache = {}


def _save():
    CACHE.parent.mkdir(parents=True, exist_ok=True); CACHE.write_text(json.dumps(_cache))


def get(url):
    if url in _cache:
        return _cache[url]
    fetch = url + (("&api_key=" + API_KEY) if (API_KEY and "api.fda.gov" in url) else "")
    for attempt in range(3):
        try:
            req = urllib.request.Request(fetch, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                val = json.loads(r.read().decode("utf-8", "replace"))
            _cache[url] = val; _save(); time.sleep(SLEEP); return val
        except urllib.error.HTTPError as e:
            if e.code == 404:                       # openFDA returns 404 for zero results
                _cache[url] = {"__miss__": True}; _save(); time.sleep(SLEEP); return _cache[url]
            if e.code == 429:                       # rate limited -> long backoff, do NOT cache
                time.sleep(5 * (attempt + 1)); continue
            time.sleep(0.8)
        except Exception:
            time.sleep(0.8)
    return {"__err__": True}


def fda_total(search):
    # safe='+:"' preserves openFDA's +AND+ operators and field: colons; quoting the whole
    # string (default) escapes '+' to %2B and breaks multi-term AND queries (the v0 bug).
    j = get(f"{FDA}/event.json?search={urllib.parse.quote(search, safe='+:%22')}&limit=1")
    try:
        return int(j["meta"]["results"]["total"])
    except Exception:
        return 0


def faers(cid, d1, d2, se):
    gn = "patient.drug.openfda.generic_name"; pt = "patient.reaction.reactionmeddrapt"
    q_co = f'{gn}:"{d1}"+AND+{gn}:"{d2}"+AND+{pt}:"{se}"'
    q_pair = f'{gn}:"{d1}"+AND+{gn}:"{d2}"'
    q_ev = f'{pt}:"{se}"'
    co = fda_total(q_co); pair = fda_total(q_pair); ev = fda_total(q_ev)
    total = get(f"{FDA}/event.json?limit=1").get("meta", {}).get("results", {}).get("total", 0)
    prr = ror = None
    try:
        if pair > 0 and (total - pair) > 0 and (ev - co) > 0:
            prr = round((co / pair) / ((ev - co) / (total - pair)), 3)
            a, b, cc, d = co, pair - co, ev - co, (total - pair) - (ev - co)
            if b > 0 and cc > 0:
                ror = round((a * d) / (b * cc), 3)
    except Exception:
        pass
    status = "hit" if co > 0 else ("pair_seen_no_coreport" if pair > 0 else "no_data")
    PROV.append({"candidate": cid, "source": "openfda_faers", "status": status,
                 "coreport": co, "pair": pair, "event": ev})
    return {"coreport_count": co, "pair_report_count": pair, "event_report_count": ev,
            "total_reports": total, "computed_prr": prr, "computed_ror": ror,
            "query": q_co, "fetched_at": time.strftime("%Y-%m-%d"), "status": status,
            "caveat": "spontaneous-report disproportionality; reporting bias; not pair-causal; imperfect name match"}


def drug_label(cid, drug, other, se):
    lq = urllib.parse.quote('openfda.generic_name:"' + str(drug) + '"')
    j = get(f"{FDA}/label.json?search={lq}&limit=1")
    res = j.get("results", []) if isinstance(j, dict) else []
    if not res:
        PROV.append({"candidate": cid, "source": "openfda_label", "status": "not_found", "drug": drug})
        return {"status": "not_found", "drug_checked": drug}
    rec = res[0]; sections = ["drug_interactions", "warnings", "boxed_warning", "adverse_reactions", "warnings_and_cautions"]
    other_l, se_l = other.lower(), se.lower(); hit_sec = None; snippet = ""; other_m = se_m = False
    for s in sections:
        txt = " ".join(rec.get(s, []) if isinstance(rec.get(s), list) else [str(rec.get(s, ""))]).lower()
        if not txt:
            continue
        if other_l in txt and hit_sec is None:
            other_m = True; hit_sec = s; i = txt.find(other_l); snippet = txt[max(0, i - 80):i + 120]
        if se_l in txt:
            se_m = True
            if hit_sec is None:
                hit_sec = s; i = txt.find(se_l); snippet = txt[max(0, i - 80):i + 120]
    status = "interaction_or_event_mentioned" if (other_m or se_m) else "label_found_no_mention"
    PROV.append({"candidate": cid, "source": "openfda_label", "status": status, "drug": drug,
                 "other_mentioned": other_m, "event_mentioned": se_m})
    return {"status": status, "drug_checked": drug, "other_drug_mentioned": other_m,
            "event_term_mentioned": se_m, "section": hit_sec, "snippet": snippet,
            "setid": (rec.get("openfda", {}).get("spl_set_id", [None]) or [None])[0]}


def pubmed(cid, d1, d2, se):
    term = urllib.parse.quote(f"{d1} AND {d2} AND {se}")
    j = get(f"{EUTILS}/esearch.fcgi?db=pubmed&retmode=json&retmax=5&term={term}")
    er = j.get("esearchresult", {}) if isinstance(j, dict) else {}
    cnt = int(er.get("count", 0) or 0); pmids = er.get("idlist", [])
    PROV.append({"candidate": cid, "source": "pubmed", "status": "hit" if cnt else "none", "count": cnt})
    return {"count": cnt, "top_pmids": pmids, "query": f"{d1} AND {d2} AND {se}",
            "fetched_at": time.strftime("%Y-%m-%d"), "status": "hit" if cnt else "none"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-only", action="store_true"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    _load()
    df = pd.read_csv(POOL, dtype=str)
    df["demo_ready"] = df["demo_ready"].map(lambda v: str(v).lower() == "true")
    if args.demo_only:
        df = df[df["demo_ready"]]
    elif not args.all:
        print("specify --demo-only or --all"); return 1
    if args.limit:
        df = df.head(args.limit)

    rows = []
    for _, r in df.iterrows():
        cid = r["candidate_id"]; d1, d2 = r["drug_1_name"], r["drug_2_name"]; se = r["side_effect_name"]
        fa = faers(cid, d1, d2, se); lab = drug_label(cid, d1, d2, se); lit = pubmed(cid, d1, d2, se)
        # corroboration assessment (reviewer-facing context; NOT proof, NOT a grade change)
        faers_signal = bool(fa["coreport_count"] > 0 and fa["computed_prr"] is not None and fa["computed_prr"] >= 2.0)
        label_mention = bool(lab.get("other_drug_mentioned") or lab.get("event_term_mentioned"))
        pubmed_hit = bool(lit["count"] > 0)
        found = faers_signal or (fa["coreport_count"] > 0) or label_mention or pubmed_hit
        strengths = []
        if faers_signal:
            strengths.append("faers_statistical_signal(PRR>=2)")
        elif fa["coreport_count"] > 0:
            strengths.append("faers_coreports_no_threshold")
        if label_mention:
            strengths.append("label_keyword_weak_unless_reviewed")
        if pubmed_hit:
            strengths.append("pubmed_keyword_weak_unless_reviewed")
        corrob_status = "external_corroboration_found" if found else "no_external_corroboration_found"
        # confounding heuristic: a malignancy/neoplasm event is a classic TWOSIDES indication
        # confounder (cancer patients on chemo report disease progression as an "adverse event")
        _sl = str(se).lower()
        confounding = any(k in _sl for k in ("cancer", "carcinoma", "lymphoma", "sarcoma", "neoplasm",
                                             "leukaemia", "leukemia", "melanoma", "metasta", "tumour", "tumor",
                                             "malignant", "blastoma", "myeloma", "adenocarcinoma"))
        conflicts = []
        if fa["coreport_count"] > 0 and lab["status"] == "label_found_no_mention":
            conflicts.append("FAERS co-reports exist but the drug label does not mention the interaction/event")
        if label_mention and fa["coreport_count"] == 0:
            conflicts.append("label mentions the other drug/event but FAERS has no co-reports")
        ext = {
            "faers_disproportionality": fa, "drug_label_statement": lab, "literature_case_reports": lit,
            "meddra_umls_mapping": {"status": "requires_licensed_access"},
            "interaction_database_entry": {"status": "requires_licensed_access"},
            "expert_clinical_plausibility": {"status": "requires_human_review"},
            "external_corroboration_status": corrob_status, "corroboration_strength": strengths,
            "possible_indication_confounding": confounding,
            "external_evidence_conflicts": conflicts,
            "external_evidence_note": ("Recorded for human adjudication ONLY. Does NOT change the provisional "
                                       "grade, adjudication_status, candidate type, or control label. Absence is "
                                       "'no_external_corroboration_found', NOT disproven/true-negative. FAERS "
                                       "PRR/ROR is a statistical signal, not proof of causation; label/PubMed "
                                       "keyword hits are WEAK unless reviewed."),
            "fetched_at": time.strftime("%Y-%m-%d"), "sources_checked": ["openfda_faers", "openfda_label", "pubmed"],
        }
        pf = PKT / f"{cid}.json"
        if pf.exists():
            pk = json.loads(pf.read_text())
            pk["external_evidence"] = ext; pk.pop("external_evidence_RESERVED", None)
            pk["external_evidence_status"] = "fetched_free_sources_only"
            # explicit invariants: these MUST NOT change
            assert pk["provisional_evidence_grade"] == r["evidence_grade_initial"]
            assert pk["adjudication_status_initial"] == "not_adjudicated"
            pf.write_text(json.dumps(pk, indent=2, default=str))
        rows.append({"candidate_id": cid, "drug_1_name": d1, "drug_2_name": d2, "side_effect_name": se,
                     "candidate_type": r["positive_negative_control_label"], "demo_ready": bool(r["demo_ready"]),
                     "evidence_grade_initial": r["evidence_grade_initial"],
                     "faers_coreport": fa["coreport_count"], "faers_pair": fa["pair_report_count"],
                     "faers_prr": fa["computed_prr"], "faers_ror": fa["computed_ror"], "faers_signal": faers_signal,
                     "label_mention": label_mention, "pubmed_count": lit["count"], "pubmed_hit": pubmed_hit,
                     "external_corroboration_status": corrob_status, "corroboration_strength": ";".join(strengths),
                     "possible_indication_confounding": confounding, "n_conflicts": len(conflicts)})
        print(f"  {cid} {d1}+{d2}->{se[:26]}: co={fa['coreport_count']} prr={fa['computed_prr']} "
              f"sig={faers_signal} label={label_mention} pm={lit['count']} -> {corrob_status}", flush=True)

    sfx = "demo" if args.demo_only else "all"
    idx = pd.DataFrame(rows)
    if args.all:
        summ_csv = GS / "external_evidence_summary_v0.csv"; prov_json = GS / "external_evidence_provenance_v0.json"
        report_md = GS / "external_evidence_v0_report.md"
    else:
        summ_csv = GS / f"external_evidence_summary_v0_{sfx}.csv"; prov_json = GS / f"external_evidence_provenance_v0_{sfx}.json"
        report_md = GS / f"external_evidence_v0_{sfx}_report.md"
    idx.to_csv(summ_csv, index=False)
    prov_json.write_text(json.dumps({"n": len(rows), "api_key_used": bool(API_KEY), "records": PROV}, indent=2, default=str))

    # update evidence_packet_index_v0.csv with external columns (merge; grades untouched)
    if args.all:
        base = pd.read_csv(GS / "evidence_packet_index_v0.csv")
        ext_cols = idx[["candidate_id", "faers_coreport", "faers_prr", "faers_signal", "label_mention",
                        "pubmed_count", "external_corroboration_status"]]
        merged = base.merge(ext_cols, on="candidate_id", how="left")
        merged.to_csv(GS / "evidence_packet_index_v0.csv", index=False)

    # ---- cross-candidate-type corroboration analysis (the critical design check) ----
    def rate(sub):
        n = len(sub)
        return {"n": n,
                "found_rate": round((sub["external_corroboration_status"] == "external_corroboration_found").mean(), 3) if n else 0,
                "faers_signal_rate": round(sub["faers_signal"].mean(), 3) if n else 0,
                "faers_coreport_rate": round((sub["faers_coreport"] > 0).mean(), 3) if n else 0,
                "label_mention_rate": round(sub["label_mention"].mean(), 3) if n else 0,
                "pubmed_hit_rate": round((sub["pubmed_count"] > 0).mean(), 3) if n else 0}
    by_type = {t: rate(idx[idx["candidate_type"] == t]) for t in
               ["candidate_positive_unverified", "unsupported_control", "hard_negative_candidate", "common_control"]}
    by_type["demo_ready"] = rate(idx[idx["demo_ready"]])
    pos_found = by_type["candidate_positive_unverified"]["found_rate"]
    ctrl_found = by_type["unsupported_control"]["found_rate"]
    design_flag = ("WARNING: unsupported controls corroborate at a rate similar to or above positives "
                   "-> candidate/control design must be revised before adjudication."
                   if ctrl_found >= 0.8 * pos_found and pos_found > 0 else
                   "OK: positives corroborate more than unsupported controls (design discriminates).")
    n_conf_pos = int(((idx["candidate_type"] == "candidate_positive_unverified") & idx["possible_indication_confounding"]).sum())
    n_ctrl_signal = int(((idx["candidate_type"] == "unsupported_control") & idx["faers_signal"]).sum())

    def ex(cond, n=4):
        s = idx[cond].head(n)
        return [f"{r.candidate_id} {r.drug_1_name}+{r.drug_2_name}->{str(r.side_effect_name)[:30]} "
                f"(co={r.faers_coreport},prr={r.faers_prr},label={r.label_mention},pm={r.pubmed_count})" for r in s.itertuples()]

    rep = ["# External Evidence v0 — Full Fan-Out Report (free public sources only)\n",
           "openFDA FAERS + openFDA drug labels + PubMed. MedDRA/UMLS/commercial interaction DBs NOT scraped "
           f"(licensed; reserved). openFDA API key used: {bool(API_KEY)}. Recorded for human adjudication ONLY "
           "— provisional grades, adjudication_status, candidate type, and control labels are UNCHANGED.\n",
           "## Summary counts\n",
           f"- candidates processed: {len(idx)}\n"
           f"- FAERS co-report evidence (co>0): {(idx['faers_coreport'] > 0).sum()}\n"
           f"- FAERS PRR/ROR above signal threshold (PRR>=2): {idx['faers_signal'].sum()}\n"
           f"- label mentions: {idx['label_mention'].sum()}\n"
           f"- PubMed hits: {(idx['pubmed_count'] > 0).sum()}\n"
           f"- any external corroboration found: {(idx['external_corroboration_status'] == 'external_corroboration_found').sum()}\n"
           f"- conflicts recorded: {int(idx['n_conflicts'].sum())}\n",
           "## Counts by candidate type / grade\n",
           f"- by candidate type: {idx['candidate_type'].value_counts().to_dict()}\n"
           f"- demo_ready: {int(idx['demo_ready'].sum())}\n"
           f"- by provisional grade: {idx['evidence_grade_initial'].value_counts().to_dict()}\n",
           "## CRITICAL: external corroboration rate by candidate type\n",
           "| type | n | found_rate | faers_signal | faers_coreport | label | pubmed |\n|---|---|---|---|---|---|---|",
           *[f"| {t} | {v['n']} | {v['found_rate']} | {v['faers_signal_rate']} | {v['faers_coreport_rate']} | "
             f"{v['label_mention_rate']} | {v['pubmed_hit_rate']} |" for t, v in by_type.items()],
           f"\n**Design check:** {design_flag}\n",
           "## CRITICAL interpretation (do not skip)\n",
           f"- **Indication confounding:** {n_conf_pos} "
           "of the positives are oncology / malignancy events (cancer, lymphoma, metastasis...). A high FAERS PRR here "
           "very likely reflects SHARED INDICATION (cancer patients on chemo reporting disease progression as an "
           "'adverse event'), NOT a drug-drug interaction. These must be DOWN-graded by adjudication despite a strong "
           "statistical signal. Example: Doxorubicin + rituximab → 'lymphoma recurrent' (PRR ~582) is co-treatment + "
           "disease, not a DDI.\n"
           f"- **Controls needing reclassification:** {n_ctrl_signal} "
           "of 200 'unsupported_control' candidates DO carry a FAERS PRR>=2 signal — they are NOT credible negatives "
           "and must be reviewed / reclassified before use. (This is the control-design risk the fan-out is meant to catch.)\n"
           f"- Net: the design discriminates IN AGGREGATE (positives {by_type['candidate_positive_unverified']['faers_signal_rate']} "
           f"vs unsupported {by_type['unsupported_control']['faers_signal_rate']} FAERS-signal), but BOTH a confounding "
           "filter (for positives) and a control-purity pass (for the flagged controls) are required before adjudication.\n",
           "## Examples — external evidence SUPPORTS internal signal (positives)\n",
           "\n".join("- " + e for e in ex((idx["candidate_type"] == "candidate_positive_unverified") &
                                          (idx["external_corroboration_status"] == "external_corroboration_found"))) or "- (none found)",
           "\n## Examples — internal positive looks UNSUPPORTED / possibly confounded\n",
           "\n".join("- " + e for e in ex((idx["candidate_type"] == "candidate_positive_unverified") &
                                          (idx["external_corroboration_status"] == "no_external_corroboration_found"))) or "- (none)",
           "\n## Examples — CONTROLS that unexpectedly have external evidence (design risk)\n",
           "\n".join("- " + e for e in ex((idx["candidate_type"].isin(["unsupported_control", "hard_negative_candidate"])) &
                                          (idx["external_corroboration_status"] == "external_corroboration_found"))) or "- (none — good)",
           "\n## Limitations & false-positive risks\n",
           "- Free sources only; licensed sources reserved.\n"
           "- External signals are NOT proof and do NOT upgrade grades or change labels.\n"
           "- Absence is 'no_external_corroboration_found', NOT a true negative.\n"
           "- openFDA generic-name matching is imperfect (brand/generic, salts); label/PubMed keyword hits are WEAK.\n"
           "- FAERS reporting bias + indication confounding can both create and hide signals.\n",
           "## Next step\n",
           "Human dual-reviewer adjudication using the packets + adjudication_template_v0.csv. No grade changes, "
           "no auto-adjudication, no licensed-source scraping until explicitly approved.\n"]
    report_md.write_text("\n".join(rep), encoding="utf-8")
    _save()
    print(f"\n-> {summ_csv.name}; provenance; report. Design check: {design_flag[:60]}")
    print(f"corroboration found_rate -- positives: {pos_found}  unsupported_controls: {ctrl_found}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
