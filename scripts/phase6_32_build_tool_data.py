#!/usr/bin/env python
"""Phase 6.32 — build the data blob for the interactive precision-DDI tool.

Exports, for every drug that has CYP enzyme data AND a resolvable name: its inhibitor/substrate profile
across the 5 CYPs, plus the GTEx liver expression and the documented subgroup capacity multipliers. The
HTML tool computes, for any chosen pair, the metabolic interaction risk per patient subgroup and names
the driving enzyme. Out -> artifacts/research/phase6/subgroup_tool_data.json
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
SUBCYPS = ["CYP2C9", "CYP2D6", "CYP3A4"]

# documented enzyme-capacity multipliers per subgroup (relative to adult baseline) + overall vulnerability
SUBGROUPS = {
    "man":     {"cap": {"CYP1A2": 1.0, "CYP2C19": 1.0, "CYP2C9": 1.0,  "CYP2D6": 1.0, "CYP3A4": 1.0}, "vuln": 1.0},
    "woman":   {"cap": {"CYP1A2": 0.62, "CYP2C19": 1.0, "CYP2C9": 0.9, "CYP2D6": 1.0, "CYP3A4": 1.5}, "vuln": 1.0},
    "elderly": {"cap": {"CYP1A2": 0.7, "CYP2C19": 0.7, "CYP2C9": 0.7,  "CYP2D6": 0.7, "CYP3A4": 0.7}, "vuln": 1.5},
    "child":   {"cap": {"CYP1A2": 0.15, "CYP2C19": 0.4, "CYP2C9": 0.4, "CYP2D6": 0.6, "CYP3A4": 0.5}, "vuln": 1.2},
}


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tpm = json.load(open(ROOT / "data/external/gtex/cyp_liver_tpm.json"))
    inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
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
    drugs = []
    seen = set()
    for d, smi in sm.items():
        k = ikey(smi)
        if not k or k not in ik2name:
            continue
        if not any(k in inhib[c] for c in CYPS):
            continue
        nm = ik2name[k].strip()
        if nm.lower() in seen:
            continue
        seen.add(nm.lower())
        drugs.append({
            "name": nm,
            "inh": {c: int(inhib[c].get(k, 0)) for c in CYPS},
            "sub": {c: int(subs[c].get(k, 0)) for c in SUBCYPS},
        })
    drugs.sort(key=lambda x: x["name"].lower())
    blob = {"cyps": CYPS, "subcyps": SUBCYPS, "tpm": tpm, "subgroups": SUBGROUPS, "drugs": drugs}
    (OUT / "subgroup_tool_data.json").write_text(json.dumps(blob, ensure_ascii=False))
    print(f"drugs in tool: {len(drugs)} | enzymes: {len(CYPS)} | subgroups: {list(SUBGROUPS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
