#!/usr/bin/env python
"""Scale the directional-mechanism test from FDA-51 to DrugBank, joined to DDInter severity.

DrugBank's interaction-type sentence encodes the directional PK mechanism at scale:
  metab_down : "The metabolism of #D can be DECREASED when combined with #D"  -> CYP inhibition
  serum_up   : "The serum concentration of #D can be INCREASED ..."           -> accumulation (same PK axis)
DDInter supplies the severity grade (Major vs Moderate/Minor). Join on the unordered
InChIKey drug pair.

Primary Q: are DrugBank CYP-metabolism-inhibition pairs enriched for DDInter Major severity?
Confound control: compare vs DrugBank PHARMACODYNAMIC pairs ("risk/severity of adverse
effects", "...activities...") -- also curated DrugBank interactions (equal "fame"), but not
a CYP-metabolism mechanism. If metab >> PD, the effect is the directional mechanism, at scale.

  python scripts/drugbank_mech_severity.py
"""
from __future__ import annotations
import csv, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]


def ikey(cache, smi):
    if smi in cache:
        return cache[smi]
    m = Chem.MolFromSmiles(str(smi))
    try:
        k = Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        k = None
    cache[smi] = k
    return k


def classify(t: str) -> str:
    t = t.lower()
    if "metabolism of" in t and "decreased" in t:
        return "metab_down"          # CYP inhibition (directional)
    if "serum concentration of" in t and "increased" in t:
        return "serum_up"            # accumulation (same PK axis)
    if "metabolism of" in t and "increased" in t:
        return "metab_up"            # induction
    if "risk or severity of adverse effects" in t:
        return "pd_adverse"          # pharmacodynamic control
    if "activities of" in t:
        return "pd_activity"         # pharmacodynamic control
    return "other"


def main() -> int:
    cache: dict = {}
    # DrugBank: unordered InChIKey pair -> mechanism class
    pair_mech: dict = {}
    with open(ROOT / "data/drugbank.tab", newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t"); next(r)
        for row in r:
            if len(row) < 6:
                continue
            k1 = ikey(cache, row[4].strip().strip('"')); k2 = ikey(cache, row[5].strip().strip('"'))
            if not k1 or not k2 or k1 == k2:
                continue
            key = frozenset((k1, k2))
            pair_mech.setdefault(key, set()).add(classify(row[3]))
    print(f"DrugBank pairs with InChIKeys: {len(pair_mech):,}", flush=True)

    # DDInter: unordered InChIKey pair -> Major
    dd = pd.read_csv(ROOT / "data/external/ddinter/ddinter_all.csv")
    dd = dd[dd.Level.isin(["Major", "Moderate", "Minor"])].copy()
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    name2smi = {str(n).strip().lower(): s for n, s in zip(smap["name"], smap["smiles"]) if isinstance(s, str)}
    rows = []
    for a, b, lvl in zip(dd.a.str.lower(), dd.b.str.lower(), dd.Level):
        if a in name2smi and b in name2smi:
            ka = ikey(cache, name2smi[a]); kb = ikey(cache, name2smi[b])
            if ka and kb and ka != kb:
                rows.append((frozenset((ka, kb)), 1 if lvl == "Major" else 0))
    ddp = {}
    for key, y in rows:
        ddp[key] = max(ddp.get(key, 0), y)   # if any grade Major -> Major
    print(f"DDInter pairs with InChIKeys: {len(ddp):,}", flush=True)

    # join
    join = [(ddp[k], pair_mech[k]) for k in ddp if k in pair_mech]
    print(f"joined (in both DrugBank AND DDInter): {len(join):,}", flush=True)
    y = np.array([j[0] for j in join])
    mech = [j[1] for j in join]
    base = y.mean()

    def has(cls):
        return np.array([cls in m for m in mech])
    cyp = has("metab_down") | has("serum_up")            # PK CYP-inhibition mechanism
    pd_ctrl = (has("pd_adverse") | has("pd_activity")) & ~cyp  # pharmacodynamic, not PK

    def rate(m, lab):
        n = int(m.sum()); k = int(y[m].sum()); p = y[m].mean() if n else float("nan")
        print(f"  {lab:38s} n={n:6d}  Major={k:5d}  P(Major)={p:.3f}", flush=True)
        return n, k, p

    print(f"\nDDInter base P(Major) = {base:.3f}  (joined n={len(join):,})")
    n1, k1, p1 = rate(cyp, "CYP-metabolism-inhibition (metab/serum)")
    n0, k0, p0 = rate(pd_ctrl, "pharmacodynamic control (adverse/activity)")
    rate(has("metab_down"), "  metab_down only (explicit CYP inhib)")
    rate(has("metab_up"), "  metab_up (induction)")

    if n1 and n0:
        table = [[k1, n1 - k1], [k0, n0 - k0]]
        orr, p = fisher_exact(table, alternative="greater")
        print(f"\n  CYP-metabolism vs pharmacodynamic-control:  OR={orr:.2f}  Fisher one-sided p={p:.2e}")
        print("  => " + ("REAL directional-mechanism effect at scale (not fame/curation): "
                         f"metab {p1:.3f} vs PD {p0:.3f}" if (p < 1e-4 and p1 > p0)
                         else f"not separable (metab {p1:.3f} vs PD {p0:.3f})"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
