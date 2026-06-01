#!/usr/bin/env python
"""Stage 4 — Intermediate-Source Representation Recovery (NO training).

Starts from the reconciled baseline_state taxonomy (scripts/stage4_baseline_
reconciliation.py), NOT the raw 417 count. Recovers the best SCIENTIFICALLY VALID
representation per drug class via intermediate sources, with hard rules:
  - no silent drops; no fake graphs for biologics/vaccines; no single fused graph
    for combinations; electrolytes are a comparison lane, not auto-molecules;
  - every external hit/miss persisted with provenance; all API responses cached;
    resumable; source disagreements recorded as conflicts, never overwritten.

Recovered SMILES are judged by the SAME smiles_qc rules that set the originals
aside, so "recovered graph" means a real molecular graph under the identical bar;
a recovered string that is actually a macromolecule/mixture/ion RECLASSIFIES.

Lanes (by baseline_state):
  1 true_mapping_failure (178)              -> RxNav ingredient -> PubChem/ChEMBL ->
                                               RDKit/smiles_qc -> single graph (or reclassify)
  2 component_or_product_level_concept (62) -> RxNav INs / DailyMed SPL -> per-ingredient
                                               structure -> COMPONENT graph set + combo flag
  3 resolved_but_graph_excluded (58)        -> 3-way representation OPTIONS (no choice baked in)
  4 biologic_or_peptide_or_vaccine (119)    -> biologic subclass + id/name (+ seq/target if avail)
  5 already_graph_usable (1499)             -> reference only, untouched

Run:
  python scripts/stage4_recovery.py --probe                 # validate lanes on knowns
  python scripts/stage4_recovery.py --full                  # all lanes, all drugs (background)
  python scripts/stage4_recovery.py --full --lanes 1 2      # subset of lanes
"""
from __future__ import annotations
import argparse, json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research import smiles_qc as QC  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
CACHE = ROOT / "data" / "stage4_cache" / "http_cache.json"
UA = "ddi-risk-explorer-stage4/1.0 (research; mailto:KW.KAREEMWALY@GMAIL.COM)"
SLEEP = 0.18
QCFG = QC.QCConfig()

# ----------------------------------------------------------------------------- cache + http
_cache: dict = {}
_cache_dirty = 0


def _load_cache():
    global _cache
    if CACHE.exists():
        try:
            _cache = json.loads(CACHE.read_text())
        except Exception:
            _cache = {}


def _save_cache(force=False):
    global _cache_dirty
    _cache_dirty += 1
    if force or _cache_dirty % 50 == 0:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(_cache))


def http_json(url: str, retries=2):
    """Cached GET -> parsed JSON (or {'__miss__':True} on 404, {'__err__':msg} on error).
    Cache key is the URL; live calls are rate-limited + retried; fully resumable."""
    if url in _cache:
        return _cache[url]
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=12) as r:
                txt = r.read().decode("utf-8", "replace")
            try:
                val = json.loads(txt)
            except Exception:
                val = {"__raw__": txt[:2000]}
            _cache[url] = val; _save_cache(); time.sleep(SLEEP)
            return val
        except urllib.error.HTTPError as e:
            if e.code == 404:
                _cache[url] = {"__miss__": True}; _save_cache(); time.sleep(SLEEP)
                return _cache[url]
            last = f"HTTP{e.code}"
        except Exception as e:
            last = f"{type(e).__name__}:{str(e)[:40]}"
        time.sleep(0.5 * (attempt + 1))
    return {"__err__": last or "unknown"}


# ----------------------------------------------------------------------------- provenance
PROV: list = []
CONFLICTS: list = []


def prov(rxcui, name, lane, source, query, status, **kw):
    rec = {"rxcui": rxcui, "name": name, "lane": lane, "source": source,
           "query": query, "status": status}
    rec.update(kw)
    PROV.append(rec)


# ----------------------------------------------------------------------------- source clients
def rxnav_related(rxcui, ttys="IN+PIN+MIN"):
    url = f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/related.json?tty={ttys}"
    j = http_json(url)
    out = {"IN": [], "PIN": [], "MIN": []}
    if isinstance(j, dict) and "relatedGroup" in j:
        for g in j["relatedGroup"].get("conceptGroup", []) or []:
            tty = g.get("tty")
            if tty in out:
                for c in g.get("conceptProperties", []) or []:
                    out[tty].append((c.get("rxcui"), c.get("name")))
    return out, ("hit" if any(out.values()) else ("miss" if "__miss__" in j or "relatedGroup" in j else "error"))


def _smiles_key(props: dict):
    for k in ("SMILES", "ConnectivitySMILES", "IsomericSMILES", "CanonicalSMILES"):
        if props.get(k):
            return props[k]
    return None


def pubchem_struct(name):
    n = urllib.parse.quote(str(name))
    url = (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{n}/"
           "property/SMILES,InChIKey,IsomericSMILES,CanonicalSMILES/JSON")
    j = http_json(url)
    props = (j.get("PropertyTable", {}).get("Properties", []) if isinstance(j, dict) else [])
    if props:
        p = props[0]
        smi = _smiles_key(p)
        if smi:
            return {"source": "pubchem", "cid": p.get("CID"), "smiles": smi,
                    "inchikey": p.get("InChIKey")}, "hit"
    return None, ("miss" if isinstance(j, dict) and "__miss__" in j else "error" if "__err__" in j else "miss")


def chembl_struct(name):
    """STRICT: exact pref_name / synonym match AND molecule_type == 'Small molecule'.
    A fuzzy q= search returns an unrelated top hit (e.g. a small molecule for the
    protein 'filgrastim'), so we require an exact name match and reject Protein /
    Antibody / Oligosaccharide / Enzyme types -> no fake graphs for biologics."""
    n = urllib.parse.quote(str(name))
    base = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
    for url in (f"{base}?pref_name__iexact={n}&limit=5",
                f"{base}?molecule_synonyms__molecule_synonym__iexact={n}&limit=5"):
        j = http_json(url)
        mols = j.get("molecules", []) if isinstance(j, dict) else []
        for m in mols:
            if m.get("molecule_type") != "Small molecule":
                continue
            ms = (m.get("molecule_structures") or {})
            smi = ms.get("canonical_smiles")
            if smi:
                return {"source": "chembl", "chembl_id": m.get("molecule_chembl_id"),
                        "smiles": smi, "inchikey": ms.get("standard_inchi_key"),
                        "molecule_type": m.get("molecule_type")}, "hit"
        if mols:  # exact name matched but not a usable small molecule -> stop, reject
            return None, "miss_nonsmall"
    return None, "miss"


def unichem_inchikey(inchikey):
    url = f"https://www.ebi.ac.uk/unichem/rest/inchikey/{inchikey}"
    j = http_json(url)
    if isinstance(j, list) and j:
        return {str(x.get("src_id")): x.get("src_compound_id") for x in j}, "hit"
    return {}, "miss"


def dailymed_ingredients(rxcui):
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?rxcui={rxcui}&pagesize=1"
    j = http_json(url)
    data = j.get("data", []) if isinstance(j, dict) else []
    if not data:
        return [], "miss"
    setid = data[0].get("setid")
    if not setid:
        return [], "miss"
    u2 = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}/ingredients.json"
    j2 = http_json(u2)
    ings = []
    if isinstance(j2, dict):
        for blk in j2.get("data", {}).get("ingredients", []) if isinstance(j2.get("data"), dict) else []:
            nm = (blk.get("name") or blk.get("active_moiety_name"))
            if nm:
                ings.append(nm)
    return ings, ("hit" if ings else "miss")


# ----------------------------------------------------------------------------- structure helpers
def classify_smiles(smiles):
    """Reuse smiles_qc: -> (canonical|None, reason, flags). reason None == real graph."""
    return QC.classify_and_canonicalize(smiles, QCFG)


# Names whose name->structure lookup returns a representative MONOMER/fragment that
# passes RDKit but is NOT a faithful small-molecule drug graph (polymers, enzymes,
# minerals, polysaccharides). Guarded so they do not become fake graphs even when a
# small SMILES resolves. (defensive; the no-fake-graph rule.)
_NONMOLECULAR_TOKENS = (
    "cellulose", "hypromellose", "hyetellose", "carbomer", "povidone", "poloxamer",
    "polyethylene glycol", "polyox", "dextran", "dextrin", "maltodextrin", "starch",
    "glucan", "polycarbophil", "colestipol", "colesevelam", "sevelamer", "polystyrene",
    "kaolin", "bentonite", "attapulgite", "talc", "simethicone", "dimethicone",
    "chondroitin", "heparin", "hyaluron", "alginate", "carrageenan", "pectin",
    "amylase", "lipase", "protease", "papain", "bromelain", "pancrelipase", "hetastarch",
    "ferric oxide", "petrolatum", "lanolin", "gelatin")


def nonmolecular_reason(name):
    n = (name or "").lower()
    for tok in _NONMOLECULAR_TOKENS:
        if tok in n:
            return f"polymer_enzyme_mineral:{tok}"
    return None


def decompose(smiles, min_heavy=3):
    """Fragment a (possibly multi-component / salt) SMILES into chemically distinct
    parts so a bis-salt of one drug (N identical organic anions) reads as ONE unique
    organic graph, while a true multi-drug combination reads as several. Returns
    {organic_graphs: [canonical, ...] (deduped), ions: [..], macromolecule: bool}."""
    out = {"organic_graphs": [], "ions": [], "macromolecule": False}
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return out
        seen = set()
        for frag in Chem.GetMolFrags(mol, asMols=True):
            nheavy = frag.GetNumHeavyAtoms()
            has_c = any(a.GetSymbol() == "C" for a in frag.GetAtoms())
            try:
                mw = Descriptors.MolWt(frag)
            except Exception:
                mw = 0
            if mw > QCFG.biologic_mw_cutoff:
                out["macromolecule"] = True
            canon = Chem.MolToSmiles(frag)
            if has_c and nheavy >= min_heavy and mw <= QCFG.biologic_mw_cutoff:
                if canon not in seen:
                    seen.add(canon); out["organic_graphs"].append(canon)
            else:
                out["ions"].append(canon)
    except Exception:
        pass
    return out


def best_structure(name, rxcui, lane):
    """Try PubChem then ChEMBL for a name; cross-check InChIKeys via UniChem; record
    conflicts. Returns dict(smiles, inchikey, source, cross_sources) or None."""
    pc, st = pubchem_struct(name)
    prov(rxcui, name, lane, "pubchem", name, st, inchikey=(pc or {}).get("inchikey"))
    cb, st2 = chembl_struct(name)
    prov(rxcui, name, lane, "chembl", name, st2, inchikey=(cb or {}).get("inchikey"))
    chosen = pc or cb
    if pc and cb and pc.get("inchikey") and cb.get("inchikey"):
        k1 = pc["inchikey"].split("-")[0]; k2 = cb["inchikey"].split("-")[0]
        if k1 != k2:  # connectivity-layer disagreement -> record, keep PubChem, do NOT overwrite
            CONFLICTS.append({"rxcui": rxcui, "name": name, "lane": lane,
                              "pubchem_inchikey": pc["inchikey"], "chembl_inchikey": cb["inchikey"]})
    if not chosen:
        return None
    cross = {}
    if chosen.get("inchikey"):
        cross, ust = unichem_inchikey(chosen["inchikey"])
        prov(rxcui, name, lane, "unichem", chosen["inchikey"], ust, n_sources=len(cross))
    chosen["cross_sources"] = sorted(cross.keys())
    return chosen


# ----------------------------------------------------------------------------- lanes
def lane_small_molecule(df, lane="1_true_mapping_failure"):
    """Recover ordinary small-molecule graphs; reclassify when structure is not one."""
    rows = []
    for _, r in df.iterrows():
        rid, nm = r["rxnorm_id"], r["name"]
        rel, rst = rxnav_related(rid)
        prov(rid, nm, lane, "rxnav", "related IN+PIN+MIN", rst,
             n_in=len(rel["IN"]), n_min=len(rel["MIN"]))
        ing_names = [n for _, n in rel["IN"]] + [n for _, n in rel["PIN"]]
        is_multi = (len(rel["IN"]) >= 2) or (len(rel["MIN"]) > 0 and len(rel["IN"]) == 0 and False)
        # candidate names: RxNorm-normalized ingredient names first (the new lever), then raw
        cand, seen = [], set()
        for c in ing_names + [nm]:
            cl = (c or "").strip().lower()
            if cl and cl not in seen:
                seen.add(cl); cand.append(c)
        found, used = None, None
        for c in cand:
            s = best_structure(c, rid, lane)
            if s:
                found, used = s, c
                break
        recovered_type, canonical, reason = "still_unresolved", "", ""
        nonmol = nonmolecular_reason(nm)
        if nonmol and found:
            # a structure resolved, but the drug is a polymer/enzyme/mineral -> the
            # SMILES is a representative monomer/fragment, NOT a faithful drug graph.
            recovered_type, reason = "reclassified_non_small_molecule", nonmol
        elif found:
            canon, reason, flags = classify_smiles(found["smiles"])
            if reason is None:
                recovered_type, canonical = "recovered_single_graph", canon
            else:
                # fragment-decompose to tell a bis-salt of ONE drug (1 unique organic)
                # from a genuine multi-component combination (>=2 unique organics).
                dec = decompose(found["smiles"])
                if len(dec["organic_graphs"]) == 1:
                    recovered_type, canonical, reason = "recovered_single_graph", dec["organic_graphs"][0], "salt_stripped"
                elif len(dec["organic_graphs"]) >= 2:
                    recovered_type = "reclassified_combination"
                elif dec["macromolecule"] or reason == "biologic_macromolecule":
                    recovered_type = "reclassified_biologic"
                elif reason == "trivial_fragment" or (dec["ions"] and not dec["organic_graphs"]):
                    recovered_type = "reclassified_inorganic"
                else:
                    recovered_type = "still_unresolved"
        rows.append({
            "rxnorm_id": rid, "name": nm, "baseline_state": r["baseline_state"],
            "recovered_type": recovered_type, "matched_name": used or "",
            "source": (found or {}).get("source", ""), "inchikey": (found or {}).get("inchikey", ""),
            "cross_sources": ";".join((found or {}).get("cross_sources", []) or []),
            "canonical_smiles": canonical, "qc_reason": reason or "",
            "n_rxnorm_ingredients": len(rel["IN"]), "multi_ingredient_hint": bool(is_multi),
        })
    return pd.DataFrame(rows)


def lane_component(df, lane="2_component"):
    """Decompose product/combination concepts into ingredient COMPONENT graphs."""
    decomp, gmap = [], []
    for _, r in df.iterrows():
        rid, nm = r["rxnorm_id"], r["name"]
        rel, rst = rxnav_related(rid)
        prov(rid, nm, lane, "rxnav", "related IN+PIN", rst, n_in=len(rel["IN"]))
        # Candidate structure names: RxNorm-normalized IN/PIN names + the product name.
        # Multi-ingredient is emergent: union the deduped organic fragments across all
        # candidates (a salt -> 1 unique organic; a true combination -> >=2).
        cand, seen = [], set()
        for c in [n for _, n in rel["IN"]] + [n for _, n in rel["PIN"]] + [nm]:
            cl = (c or "").strip().lower()
            if cl and cl not in seen:
                seen.add(cl); cand.append(c)
        uniq_graphs, ions, comp_names = {}, [], []
        for inm in cand:
            s = best_structure(inm, rid, lane)
            if not s:
                continue
            comp_names.append(inm)
            dec = decompose(s["smiles"])
            for g in dec["organic_graphs"]:
                uniq_graphs.setdefault(g, (inm, (s or {}).get("source", "")))
            ions.extend(dec["ions"])
        if not comp_names:  # nothing resolved from any candidate -> DailyMed SPL fallback
            dm, dst = dailymed_ingredients(rid)
            prov(rid, nm, lane, "dailymed", "spl ingredients", dst, n=len(dm))
            for inm in dm:
                s = best_structure(inm, rid, lane)
                if s:
                    comp_names.append(inm)
                    for g in decompose(s["smiles"])["organic_graphs"]:
                        uniq_graphs.setdefault(g, (inm, s.get("source", "")))
        for g, (inm, src) in uniq_graphs.items():
            gmap.append({"product_rxnorm_id": rid, "product_name": nm,
                         "ingredient_name": inm, "component_type": "component_graph",
                         "canonical_smiles": g, "source": src})
        n_comp_graphs = len(uniq_graphs)
        rec = ("recovered_component_graphs" if n_comp_graphs >= 1 else "still_unresolved")
        decomp.append({"rxnorm_id": rid, "name": nm, "baseline_state": r["baseline_state"],
                       "n_candidates_tried": len(cand), "n_component_graphs": n_comp_graphs,
                       "n_ion_fragments": len(ions),
                       "components": " | ".join(uniq_graphs.keys()),
                       "ingredients": " | ".join(x for x in comp_names if x),
                       "recovered_type": rec})
    return pd.DataFrame(decomp), pd.DataFrame(gmap)


def _biologic_subclass(name):
    n = (name or "").lower()
    if "vaccine" in n or "antigen" in n or "toxoid" in n:
        return "vaccine_or_antigen"
    if n.endswith("mab") or "mab " in n:
        return "monoclonal_antibody"
    if "insulin" in n:
        return "insulin_analog"
    if "interferon" in n:
        return "interferon"
    if "heparin" in n or n.endswith("parin"):
        return "polysaccharide_anticoagulant"
    if "globulin" in n or "immune" in n:
        return "immunoglobulin"
    if "factor" in n:
        return "clotting_factor"
    if n.endswith("ase") or "enzyme" in n:
        return "enzyme"
    if n.endswith("tide") or "peptide" in n:
        return "peptide"
    return "other_biologic"


def lane_biologic(df, lane="4_biologic"):
    rows = []
    for _, r in df.iterrows():
        rid, nm = r["rxnorm_id"], r["name"]
        rel, rst = rxnav_related(rid)
        prov(rid, nm, lane, "rxnav", "related IN", rst, n_in=len(rel["IN"]))
        sub = _biologic_subclass(nm)
        rows.append({
            "rxnorm_id": rid, "name": nm, "baseline_state": r["baseline_state"],
            "biologic_subclass": sub,
            "rxnorm_ingredient": (rel["IN"][0][1] if rel["IN"] else ""),
            # honest availability flags: sequence/target need a curated biologic DB (UniProt/
            # DrugBank biotech) — not recovered here; representation is category + id/name.
            "has_sequence": False, "has_target": False,
            "representation": "biologic_category+id+name_embedding",
            "recovered_type": "recovered_non_graph_representation",
            "should_become_graph": False,
        })
    return pd.DataFrame(rows)


def lane_inorganic(df, lane="3_inorganic"):
    """3 representation OPTIONS per electrolyte; NO choice baked in."""
    rows = []
    inval = pd.read_csv(ROOT / "data" / "invalid_smiles.csv", dtype={"rxnorm_id": str})
    smi_of = dict(zip(inval["rxnorm_id"], inval["smiles"]))
    for _, r in df.iterrows():
        rid, nm = r["rxnorm_id"], r["name"]
        ion_smi = smi_of.get(rid, "")
        formula, n_heavy = "", None
        if ion_smi:
            try:
                from rdkit import Chem
                from rdkit.Chem import rdMolDescriptors
                m = Chem.MolFromSmiles(ion_smi)
                if m is not None:
                    formula = rdMolDescriptors.CalcMolFormula(m)
                    n_heavy = m.GetNumHeavyAtoms()
            except Exception:
                pass
        rows.append({
            "rxnorm_id": rid, "name": nm, "baseline_state": r["baseline_state"],
            "ion_smiles": ion_smi, "ion_formula": formula, "n_heavy_atoms": n_heavy,
            "optionA_current_fallback": "id+name+category (electrolyte) embedding",
            "optionB_ion_formula": (f"ion/formula features ({formula})" if formula else "ion/formula features"),
            "optionC_ion_graph_ablation": (ion_smi if ion_smi else "n/a"),
            "recommended_default": "optionA_or_B (category/ion features); optionC is ablation-only",
            "recovered_type": "representation_options_3way",
            "should_become_ordinary_graph": False,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- aggregation
def after_is_graph(recovered_type, had_graph):
    return bool(had_graph) or recovered_type in ("recovered_single_graph", "recovered_component_graphs")


def build_outputs(base, lane_results):
    """Merge per-lane recovered_type back onto the full inventory, recompute pair/label
    coverage before vs after, assert the no-drop invariant, write all artifacts+tables."""
    after = dict(zip(base["rxnorm_id"], np.where(base["has_graph"], "graph", "still_unresolved")))
    detail = {}
    for name, dfr in lane_results.items():
        if dfr is None or "recovered_type" not in dfr:
            continue
        for _, r in dfr.iterrows():
            after[r["rxnorm_id"]] = r["recovered_type"]
            detail[r["rxnorm_id"]] = name

    drec = base.copy()
    drec["recovered_type"] = drec["rxnorm_id"].map(after)
    drec["recovery_lane_run"] = drec["rxnorm_id"].map(detail).fillna("none")
    drec["after_is_graph"] = [after_is_graph(t, hg) for t, hg in zip(drec["recovered_type"], drec["has_graph"])]
    drec.to_csv(S4 / "stage4_drug_representation_after_recovery.csv", index=False)

    # ---- Table 1: drug-level recovery by baseline_state ----
    t1 = []
    for s, sub in drec.groupby("baseline_state"):
        t1.append({
            "baseline_state": s, "n_drugs": len(sub),
            "recovered_single_graph": int((sub["recovered_type"] == "recovered_single_graph").sum()),
            "recovered_component_graphs": int((sub["recovered_type"] == "recovered_component_graphs").sum()),
            "recovered_non_graph_representation": int(sub["recovered_type"].isin(
                ["recovered_non_graph_representation", "representation_options_3way",
                 "reclassified_biologic", "reclassified_inorganic", "reclassified_combination",
                 "reclassified_non_small_molecule"]).sum()),
            "still_unresolved": int(sub["recovered_type"].isin(["still_unresolved", "no_structure"]).sum()),
            "examples": ", ".join(sub.sort_values("n_pair_rows", ascending=False)["name"].head(3)),
        })
    pd.DataFrame(t1).to_csv(S4 / "stage4_recovery_summary.csv", index=False)

    # ---- pair + label coverage before/after (no-drop invariant) ----
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str, "pair_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    band = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev, bnd = band["severity"].to_numpy(), band["band"].to_numpy()
    sr = np.array([(x in ("serious", "severe", "fatal")) and (b in ("rare", "extreme")) for x, b in zip(sev, bnd)])
    aig = dict(zip(drec["rxnorm_id"], drec["after_is_graph"]))
    hg = dict(zip(base["rxnorm_id"], base["has_graph"].astype(bool)))
    g1b = pairs["ID1"].map(hg).fillna(False).to_numpy(); g2b = pairs["ID2"].map(hg).fillna(False).to_numpy()
    g1a = pairs["ID1"].map(aig).fillna(False).to_numpy(); g2a = pairs["ID2"].map(aig).fillna(False).to_numpy()

    def tier(a, b):
        s = int(a) + int(b)
        return {2: "both_graph", 1: "one_graph", 0: "no_graph"}[s]
    before_t = np.array([tier(a, b) for a, b in zip(g1b, g2b)])
    after_t = np.array([tier(a, b) for a, b in zip(g1a, g2a)])
    n_pairs = len(pairs)
    t2 = []
    for typ in ("both_graph", "one_graph", "no_graph"):
        bef = int((before_t == typ).sum()); aft = int((after_t == typ).sum())
        t2.append({"pair_representation_type": typ, "before_pairs": bef, "after_pairs": aft,
                   "delta": aft - bef, "percent_of_all_pairs": round(100 * aft / n_pairs, 3)})
    pd.DataFrame(t2).to_csv(S4 / "stage4_pair_representation_coverage_before_after.csv", index=False)
    assert (after_t == "both_graph").sum() >= (before_t == "both_graph").sum(), "NO-DROP VIOLATED (pairs)"

    # ---- Table 3: association-level impact of upgraded drugs ----
    upgraded = {rid for rid, t in after.items()
                if t in ("recovered_single_graph", "recovered_component_graphs")}
    up_mask = (pairs["ID1"].isin(upgraded) | pairs["ID2"].isin(upgraded)).to_numpy()
    up_rows = np.where(up_mask)[0]
    sr_touched = int((np.asarray(Y[up_rows].sum(0)).ravel() > 0)[sr].sum()) if len(up_rows) else 0
    t3 = [{"representation_upgrade_type": "fallback->graph/component (recovered)",
           "n_pairs": int(up_mask.sum()),
           "n_associations": int(np.asarray(Y[up_rows].sum(1)).ravel().sum()) if len(up_rows) else 0,
           "serious_rare_labels_touched": sr_touched}]
    pd.DataFrame(t3).to_csv(S4 / "stage4_association_impact.csv", index=False)

    # ---- Table 4: label reachability before/after ----
    bg_before = np.where((g1b & g2b))[0]; bg_after = np.where((g1a & g2a))[0]
    reach_b = np.asarray(Y[bg_before].sum(0)).ravel() > 0
    reach_a = np.asarray(Y[bg_after].sum(0)).ravel() > 0
    t4 = [{"labels_before": int(reach_b.sum()), "labels_after": int(reach_a.sum()),
           "serious_rare_before": int((reach_b & sr).sum()), "serious_rare_after": int((reach_a & sr).sum()),
           "delta_labels": int(reach_a.sum() - reach_b.sum()),
           "delta_serious_rare": int((reach_a & sr).sum() - (reach_b & sr).sum())}]
    pd.DataFrame(t4).to_csv(S4 / "stage4_label_reachability_before_after.csv", index=False)
    assert reach_a.sum() >= reach_b.sum(), "NO-DROP VIOLATED (labels)"

    # ---- Table 5: remaining failures, split per-drug into unavoidable vs improvable ----
    unres = drec[drec["recovered_type"].isin(["still_unresolved", "no_structure"])].copy()

    # strongest signal: an EXACT ChEMBL name match whose molecule_type was NOT a small
    # molecule (Protein/Antibody/Oligosaccharide/Enzyme) -> confirmed non-small-molecule.
    nonsmall_ids = {p["rxcui"] for p in PROV if p.get("source") == "chembl"
                    and p.get("status") == "miss_nonsmall"}

    def _verdict(rid, nm):
        if rid in nonsmall_ids or nonmolecular_reason(nm) or _biologic_subclass(nm) != "other_biologic":
            return "scientifically_unavoidable_non_small_molecule"
        return "improvable_mapping_gap"
    unres["verdict"] = [_verdict(rid, n) for rid, n in zip(unres["rxnorm_id"], unres["name"])]
    unres[["rxnorm_id", "name", "baseline_state", "recovered_type", "verdict"]].to_csv(
        S4 / "stage4_unresolved_drugs.csv", index=False)
    t5 = []
    for (s, v), sub in unres.groupby(["baseline_state", "verdict"]):
        t5.append({"reason": f"{s}: no usable structure after recovery", "verdict": v,
                   "n_drugs": len(sub),
                   "examples": ", ".join(sub.sort_values("n_pair_rows", ascending=False)["name"].head(3)),
                   "scientifically_unavoidable_or_improvable":
                       ("scientifically_unavoidable" if v.startswith("scientifically") else "improvable")})
    pd.DataFrame(t5).to_csv(S4 / "stage4_unresolved_after_recovery.csv", index=False)

    return drec, pd.DataFrame(t1), pd.DataFrame(t2), pd.DataFrame(t3), pd.DataFrame(t4), pd.DataFrame(t5)


def write_provenance():
    src_status = {}
    for p in PROV:
        key = (p["source"], p["status"])
        src_status[f"{p['source']}:{p['status']}"] = src_status.get(f"{p['source']}:{p['status']}", 0) + 1
    obj = {"n_records": len(PROV), "source_status_counts": src_status,
           "n_conflicts": len(CONFLICTS), "conflicts": CONFLICTS[:200], "records": PROV}
    (S4 / "stage4_recovery_provenance.json").write_text(json.dumps(obj, indent=2, default=str))
    return src_status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="validate each lane on a few known drugs")
    ap.add_argument("--full", action="store_true", help="run all selected lanes on all drugs")
    ap.add_argument("--lanes", nargs="+", default=["1", "2", "3", "4"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    S4.mkdir(parents=True, exist_ok=True)
    _load_cache()
    base = pd.read_csv(S4 / "stage4_baseline_reconciliation.csv", dtype={"rxnorm_id": str})

    sel = {
        "1": ("true_mapping_failure", lane_small_molecule),
        "2": ("component_or_product_level_concept", None),
        "3": ("resolved_but_graph_excluded", lane_inorganic),
        "4": ("biologic_or_peptide_or_vaccine", lane_biologic),
    }
    if args.probe:
        # known drugs that exercise each lane's decision branches
        knownames = {"1": ["Hetastarch", "Papain", "Pancrelipase"],
                     "2": ["Aminophylline", "Calcium Gluconate"],
                     "3": ["Potassium Chloride", "Calcium"],
                     "4": ["adalimumab", "Insulin Glargine"]}
        for ln in args.lanes:
            state, _ = sel[ln]
            sub = base[(base["baseline_state"] == state) & (base["name"].isin(knownames[ln]))]
            if sub.empty:
                sub = base[base["baseline_state"] == state].head(2)
            print(f"\n=== PROBE lane {ln} ({state}) on {sub['name'].tolist()} ===")
            if ln == "2":
                d, g = lane_component(sub); print(d.to_string(index=False)); print(g.to_string(index=False))
            else:
                print(sel[ln][1](sub).to_string(index=False))
        write_provenance(); _save_cache(force=True)
        print(f"\nprovenance records={len(PROV)} conflicts={len(CONFLICTS)}")
        return 0

    if not args.full:
        print("Specify --probe or --full"); return 1

    t0 = time.time(); results = {}
    comp_gmap = None
    for ln in args.lanes:
        state, fn = sel[ln]
        sub = base[base["baseline_state"] == state]
        if args.limit:
            sub = sub.head(args.limit)
        print(f"[lane {ln}] {state}: {len(sub)} drugs ...", flush=True)
        if ln == "2":
            d, comp_gmap = lane_component(sub)
            d.to_csv(S4 / "stage4_component_decomposition.csv", index=False)
            comp_gmap.to_csv(S4 / "stage4_component_graph_map.csv", index=False)
            results["component"] = d
        elif ln == "1":
            d = lane_small_molecule(sub); d.to_csv(S4 / "stage4_true_mapping_recovery.csv", index=False)
            results["true_mapping"] = d
        elif ln == "3":
            d = lane_inorganic(sub); d.to_csv(S4 / "stage4_inorganic_representation_options.csv", index=False)
            results["inorganic"] = d
        elif ln == "4":
            d = lane_biologic(sub); d.to_csv(S4 / "stage4_biologic_representation_map.csv", index=False)
            results["biologic"] = d
        _save_cache(force=True)

    drec, t1, t2, t3, t4, t5 = build_outputs(base, results)
    src_status = write_provenance(); _save_cache(force=True)

    print("\n" + "=" * 84)
    print(" STAGE 4 RECOVERY — SUMMARY")
    print("=" * 84)
    print("[Table 1] drug recovery by baseline_state\n" + t1.to_string(index=False))
    print("\n[Table 2] pair representation before/after\n" + t2.to_string(index=False))
    print("\n[Table 4] label reachability before/after\n" + t4.to_string(index=False))
    print("\n[Table 5] remaining failures\n" + t5.to_string(index=False))
    print(f"\nprovenance: {src_status}\nconflicts: {len(CONFLICTS)}  runtime: {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
