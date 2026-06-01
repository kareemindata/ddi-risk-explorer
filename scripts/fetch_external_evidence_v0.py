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
import argparse, json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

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
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                val = json.loads(r.read().decode("utf-8", "replace"))
            _cache[url] = val; _save(); time.sleep(SLEEP); return val
        except urllib.error.HTTPError as e:
            if e.code == 404:
                _cache[url] = {"__miss__": True}; _save(); time.sleep(SLEEP); return _cache[url]
            time.sleep(0.6)
        except Exception:
            time.sleep(0.6)
    return {"__err__": True}


def fda_total(search):
    j = get(f"{FDA}/event.json?search={urllib.parse.quote(search)}&limit=1")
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
        # conflict notes (recorded, not resolved)
        conflicts = []
        if fa["status"] == "hit" and lab["status"] == "label_found_no_mention":
            conflicts.append("FAERS co-reports exist but the drug label does not mention the interaction/event")
        if lab.get("other_drug_mentioned") and fa["status"] == "no_data":
            conflicts.append("label mentions the other drug but FAERS has no co-reports")
        ext = {
            "faers_disproportionality": fa, "drug_label_statement": lab, "literature_case_reports": lit,
            "meddra_umls_mapping": {"status": "requires_licensed_access"},
            "interaction_database_entry": {"status": "requires_licensed_access"},
            "expert_clinical_plausibility": {"status": "requires_human_review"},
            "external_evidence_conflicts": conflicts,
            "external_evidence_note": ("Recorded for human adjudication only. Does NOT change the provisional "
                                       "grade or adjudication_status. External signal is not proof of DDI causation."),
            "fetched_at": time.strftime("%Y-%m-%d"),
        }
        # update packet JSON (grade + adjudication UNCHANGED)
        pf = PKT / f"{cid}.json"
        if pf.exists():
            pk = json.loads(pf.read_text())
            pk["external_evidence"] = ext
            pk.pop("external_evidence_RESERVED", None)
            pk["external_evidence_status"] = "fetched_free_sources_only"
            pf.write_text(json.dumps(pk, indent=2, default=str))
        rows.append({"candidate_id": cid, "drug_1_name": d1, "drug_2_name": d2, "side_effect_name": se,
                     "candidate_type": r["positive_negative_control_label"],
                     "faers_coreport": fa["coreport_count"], "faers_prr": fa["computed_prr"], "faers_ror": fa["computed_ror"],
                     "label_mention": (lab.get("other_drug_mentioned") or lab.get("event_term_mentioned")),
                     "pubmed_count": lit["count"], "n_conflicts": len(conflicts),
                     "external_status": f'faers={fa["status"]};label={lab["status"]};pubmed={lit["status"]}'})
        print(f"  {cid} {d1}+{d2}->{se[:30]}: faers_co={fa['coreport_count']} prr={fa['computed_prr']} "
              f"label={lab['status']} pubmed={lit['count']}", flush=True)

    sfx = "demo" if args.demo_only else "all"
    pd.DataFrame(rows).to_csv(GS / f"external_evidence_index_v0_{sfx}.csv", index=False)
    (GS / f"external_evidence_provenance_v0_{sfx}.json").write_text(json.dumps(
        {"n": len(rows), "records": PROV}, indent=2, default=str))
    idx = pd.DataFrame(rows)
    rep = [f"# External Evidence v0 ({sfx}) — free public sources only\n",
           "openFDA FAERS + openFDA drug labels + PubMed. MedDRA/UMLS/commercial DBs NOT scraped "
           "(licensed; reserved). Recorded for human adjudication ONLY — provisional grades and "
           "adjudication_status are UNCHANGED.\n",
           f"- candidates processed: {len(idx)}\n"
           f"- FAERS co-reports >0: {(idx['faers_coreport'].astype(float) > 0).sum()}\n"
           f"- label mention: {idx['label_mention'].sum()}\n"
           f"- PubMed hits: {(idx['pubmed_count'].astype(float) > 0).sum()}\n"
           f"- conflicts recorded: {int(idx['n_conflicts'].astype(int).sum())}\n",
           "## Per-candidate\n",
           "| candidate | pair → event | faers_co | faers_prr | label | pubmed | conflicts |\n|---|---|---|---|---|---|---|",
           *[f"| {r.candidate_id} | {r.drug_1_name}+{r.drug_2_name}→{str(r.side_effect_name)[:28]} | "
             f"{r.faers_coreport} | {r.faers_prr} | {r.label_mention} | {r.pubmed_count} | {r.n_conflicts} |"
             for r in idx.itertuples()],
           "\n## Limitations\n- Free sources only; licensed sources reserved.\n"
           "- External signals are NOT proof and do NOT upgrade grades.\n"
           "- Absence of external evidence is NOT a true negative.\n- openFDA generic-name matching is imperfect.\n"]
    (GS / f"external_evidence_v0_{sfx}_report.md").write_text("\n".join(rep), encoding="utf-8")
    _save()
    print(f"\n-> external_evidence_index_v0_{sfx}.csv ; provenance + report written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
