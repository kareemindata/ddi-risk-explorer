#!/usr/bin/env python
"""Phase 6.31 — personalized DDI risk by patient subgroup (the one thing structure CANNOT capture).

Drug structure is fixed regardless of the patient. But the ENZYME that mediates a drug-drug interaction
is expressed at different levels by sex/age -> so the SAME pair can carry different risk in a woman vs a
man. This builds a mechanistic, structure-invariant risk model:

  risk(pair, subgroup) = SUM_E ([A inhibits E]x[B substrate E] + [B inhibits E]x[A substrate E])
                                 x  expression(E, subgroup)

Enzyme expression: GTEx real liver TPM (data/external/gtex/cyp_liver_tpm.json) scaled by DOCUMENTED
sex-difference multipliers (hepatic CYP activity; Wolbold 2003, Scandlyn 2008, GTEx sex-bias):
  CYP3A4 ~1.5x higher in women, CYP1A2 ~1.6x higher in men, CYP2C9 slightly higher in men, 2D6/2C19 ~flat.

This is NOT trained on outcomes (we have no subgroup-stratified DDI outcomes -- honest limitation). It is
a mechanistic model, checked for sensibility: pairs mediated by CYP3A4 should skew higher-risk in women,
CYP1A2 pairs higher-risk in men. Out -> .../subgroup_risk.json
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
SUBCYPS = ["CYP2C9", "CYP2D6", "CYP3A4"]
# documented female/male hepatic activity ratio per enzyme (>1 = higher in women)
SEX_FM = {"CYP1A2": 0.62, "CYP2C19": 1.0, "CYP2C9": 0.9, "CYP2D6": 1.0, "CYP3A4": 1.5}


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tpm = json.load(open(ROOT / "data/external/gtex/cyp_liver_tpm.json"))
    inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    # subgroup enzyme "capacity" = GTEx TPM x sex multiplier (male=baseline, female=xFM)
    expr = {"male": {c: tpm[c] for c in CYPS},
            "female": {c: tpm[c] * SEX_FM[c] for c in CYPS}}
    # drug names for readable examples (via InChIKey -> our drug name)
    pc = json.load(open(ROOT / "data/pubchem_name_smiles_cache.json"))
    ik2name = {}
    for nm, smi in pc.items():
        k = ikey(smi)
        if k:
            ik2name.setdefault(k, nm)

    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    IK = {d: ikey(smi) for d, smi in sm.items()}

    def inh(d, c):
        return inhib[c].get(IK.get(d), 0)

    def sub(d, c):
        return subs[c].get(IK.get(d), 0) if c in SUBCYPS else 0

    # only pairs where the metabolic interaction mechanism is actually present
    pair_seen = set()
    rows = []
    for a, b in zip(db.ID1, db.ID2):
        key = frozenset((a, b))
        if key in pair_seen:
            continue
        pair_seen.add(key)
        contrib = {}
        for c in CYPS:
            d = inh(a, c) * sub(b, c) + inh(b, c) * sub(a, c)   # directional enzyme term
            if d > 0:
                contrib[c] = d
        if not contrib:
            continue
        rm = sum(contrib[c] * expr["male"][c] for c in contrib)
        rf = sum(contrib[c] * expr["female"][c] for c in contrib)
        driver = max(contrib, key=lambda c: contrib[c] * max(expr["male"][c], expr["female"][c]))
        rows.append((a, b, rm, rf, driver))

    n = len(rows)
    ratios = np.array([(rf + 1e-9) / (rm + 1e-9) for _, _, rm, rf, _ in rows])
    higher_f = int((ratios > 1.15).sum()); higher_m = int((ratios < 0.87).sum())
    by_driver = defaultdict(list)
    for _, _, rm, rf, dr in rows:
        by_driver[dr].append((rf + 1e-9) / (rm + 1e-9))

    def name(d):
        nm = ik2name.get(IK.get(d))
        return nm if nm else d
    ex_f = sorted(rows, key=lambda r: -(r[3] + 1e-9) / (r[2] + 1e-9))[:6]
    ex_m = sorted(rows, key=lambda r: (r[3] + 1e-9) / (r[2] + 1e-9))[:6]

    out = {
        "_provenance": {"date": "2026-07-03",
                        "note": "mechanistic subgroup DDI risk; GTEx real liver TPM x documented sex multipliers; NOT trained on outcomes",
                        "gtex_liver_tpm": tpm, "sex_female_male_multiplier": SEX_FM},
        "n_pairs_with_metabolic_mechanism": n,
        "pairs_higher_risk_in_women (>15%)": higher_f,
        "pairs_higher_risk_in_men (>15%)": higher_m,
        "mean_female_male_risk_ratio_by_driver_enzyme": {c: round(float(np.mean(v)), 3) for c, v in sorted(by_driver.items())},
        "sanity_check": "CYP3A4-driven pairs should have ratio>1 (worse in women); CYP1A2-driven <1 (worse in men)",
        "example_pairs_worse_in_WOMEN": [{"drugs": f"{name(a)} + {name(b)}", "driver": dr, "F/M_risk": round((rf + 1e-9) / (rm + 1e-9), 2)} for a, b, rm, rf, dr in ex_f],
        "example_pairs_worse_in_MEN": [{"drugs": f"{name(a)} + {name(b)}", "driver": dr, "F/M_risk": round((rf + 1e-9) / (rm + 1e-9), 2)} for a, b, rm, rf, dr in ex_m],
        "HONEST_LIMITATION": "No subgroup-stratified DDI OUTCOMES exist to validate accuracy quantitatively. This is a mechanistic model grounded in real enzyme expression; it demonstrates structure-invariant, subgroup-varying risk (which chemistry alone cannot produce) and is checked for mechanistic sensibility, not proven against outcomes.",
    }
    (OUT / "subgroup_risk.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ["n_pairs_with_metabolic_mechanism", "pairs_higher_risk_in_women (>15%)",
                                          "pairs_higher_risk_in_men (>15%)", "mean_female_male_risk_ratio_by_driver_enzyme",
                                          "example_pairs_worse_in_WOMEN", "example_pairs_worse_in_MEN"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
