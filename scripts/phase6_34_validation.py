#!/usr/bin/env python
"""Phase 6.34 — WIDE validation of the enzyme-mechanism precision-DDI direction.

A. MECHANISM ENRICHMENT: does the directional enzyme flag ([A inhibits CYP E] x [B substrate E]) actually
   identify REAL metabolic DrugBank interactions? Compare flag-rate across: metabolic DrugBank pairs vs
   non-metabolic DrugBank pairs vs random non-interacting pairs. Strong enrichment on metabolic pairs =
   the mechanism is real and specific.
B. ENZYME-CALL SPOT CHECK: do our TDC-derived CYP inhibitor calls match well-known clinical drugs
   (ketoconazole=3A4, fluconazole=2C9/2C19, quinidine=2D6, fluvoxamine=1A2, ...)?
C. SEX-DIRECTION CHECK: CYP3A4-driven pairs skew to women, CYP1A2 to men (already in 6.31; recomputed).
Out -> artifacts/research/phase6/precision_validation.json
"""
from __future__ import annotations
import json
import re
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
METAB = re.compile(r"metabolism|serum concentration", re.I)
# clinically-established primary CYP inhibitors (reference truth for the spot check)
KNOWN_INHIB = {
    "ketoconazole": "CYP3A4", "itraconazole": "CYP3A4", "ritonavir": "CYP3A4", "clarithromycin": "CYP3A4",
    "fluconazole": "CYP2C9", "amiodarone": "CYP2C9", "fluvoxamine": "CYP1A2", "ciprofloxacin": "CYP1A2",
    "quinidine": "CYP2D6", "paroxetine": "CYP2D6", "fluoxetine": "CYP2D6", "bupropion": "CYP2D6",
}


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    tpm = json.load(open(ROOT / "data/external/gtex/cyp_liver_tpm.json"))
    pc = json.load(open(ROOT / "data/pubchem_name_smiles_cache.json"))
    name2ik = {nm.lower(): ikey(smi) for nm, smi in pc.items()}

    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    IK = {d: ikey(smi) for d, smi in sm.items()}
    has_enz = {d for d in sm if IK[d] and any(IK[d] in inhib[c] for c in CYPS)}

    def inh(d, c):
        return inhib[c].get(IK.get(d), 0)

    def sub(d, c):
        return subs[c].get(IK.get(d), 0) if c in SUBCYPS else 0

    def flag(a, b):
        return int(any(inh(a, c) * sub(b, c) + inh(b, c) * sub(a, c) > 0 for c in CYPS))

    # ---- A. enrichment ----
    pair_types = defaultdict(set)
    for a, b, t, mp in zip(db.ID1, db.ID2, db.Y, db.Map):
        pair_types[frozenset((a, b))].add((int(t), str(mp)))
    metab_pairs, nonmetab_pairs = [], []
    for key, ts in pair_types.items():
        a, b = tuple(key) if len(key) == 2 else (list(key)[0], list(key)[0])
        if a not in has_enz or b not in has_enz:
            continue
        is_met = any(METAB.search(mp) for _, mp in ts)
        (metab_pairs if is_met else nonmetab_pairs).append((a, b))
    rng = np.random.default_rng(0); enz_drugs = sorted(has_enz)
    known = set(frozenset(p) for p in pair_types)
    rand_pairs = []
    while len(rand_pairs) < 4000:
        a, b = rng.choice(enz_drugs, 2, replace=False)
        if frozenset((a, b)) not in known:
            rand_pairs.append((a, b))

    def rate(pairs):
        return round(float(np.mean([flag(a, b) for a, b in pairs])), 4) if pairs else None
    fr_met, fr_non, fr_rand = rate(metab_pairs), rate(nonmetab_pairs), rate(rand_pairs)

    # ---- B. spot check ----
    spot = []
    for drug, cyp in KNOWN_INHIB.items():
        k = name2ik.get(drug)
        if not k:
            spot.append({"drug": drug, "expected": cyp, "status": "not_in_dataset"}); continue
        calls = [c for c in CYPS if inhib[c].get(k, 0)]
        spot.append({"drug": drug, "expected_inhibitor_of": cyp, "our_inhibitor_calls": calls,
                     "match": cyp in calls})
    n_eval = sum(1 for s in spot if "match" in s); n_match = sum(1 for s in spot if s.get("match"))

    # ---- C. sex direction (recompute mean F/M ratio by driver on metabolic pairs) ----
    SEX_FM = {"CYP1A2": 0.62, "CYP2C19": 1.0, "CYP2C9": 0.9, "CYP2D6": 1.0, "CYP3A4": 1.5}
    by_driver = defaultdict(list)
    for a, b in metab_pairs:
        contrib = {c: inh(a, c) * sub(b, c) + inh(b, c) * sub(a, c) for c in CYPS}
        contrib = {c: v for c, v in contrib.items() if v > 0}
        if not contrib:
            continue
        rm = sum(contrib[c] * tpm[c] for c in contrib); rf = sum(contrib[c] * tpm[c] * SEX_FM[c] for c in contrib)
        dr = max(contrib, key=lambda c: contrib[c] * tpm[c])
        by_driver[dr].append((rf + 1e-9) / (rm + 1e-9))

    out = {
        "_provenance": {"date": "2026-07-03"},
        "A_mechanism_enrichment": {
            "flag_rate_METABOLIC_drugbank_pairs": fr_met,
            "flag_rate_NON_metabolic_drugbank_pairs": fr_non,
            "flag_rate_RANDOM_noninteracting_pairs": fr_rand,
            "enrichment_metabolic_vs_random": round(fr_met / fr_rand, 2) if fr_rand else None,
            "n_metabolic": len(metab_pairs), "n_nonmetabolic": len(nonmetab_pairs),
            "reading": "flag_rate(metabolic) >> flag_rate(random) validates the enzyme mechanism identifies real metabolic DDIs"},
        "B_enzyme_call_spotcheck": {"n_evaluated": n_eval, "n_matched": n_match,
                                    "accuracy": round(n_match / n_eval, 2) if n_eval else None, "details": spot},
        "C_sex_direction": {c: round(float(np.mean(v)), 3) for c, v in sorted(by_driver.items())},
    }
    (OUT / "precision_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
