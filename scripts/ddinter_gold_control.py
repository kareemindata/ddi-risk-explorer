#!/usr/bin/env python
"""Is the gold-CYP enrichment a REAL directional-mechanism effect, or just a
drug-prominence confound (FDA lists famous dangerous drugs)?

Decisive control: restrict to pairs where BOTH drugs carry a gold FDA CYP role,
then compare Major (serious) rate for
  DIRECTIONAL pairs   : A inhibits CYP-c AND B is substrate of CYP-c (or reverse)  -- the mechanism
  NON-DIRECTIONAL pairs: both gold, but no matching inhibitor->substrate relation  -- same fame, no mechanism
Both groups are equally "famous gold drugs", so a higher Major rate in DIRECTIONAL
can only come from the directional mechanism, not from drug prominence.

  python scripts/ddinter_gold_control.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
DD = ROOT / "data/external/ddinter"
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4", "CYP2C8", "CYP2B6", "CYP2E1"]


def main() -> int:
    dd = pd.read_csv(DD / "ddinter_all.csv")
    dd = dd[dd.Level.isin(["Major", "Moderate", "Minor"])].copy()
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    known = {str(n).strip().lower() for n, s in zip(smap["name"], smap["smiles"]) if isinstance(s, str)}
    dd["al"] = dd.a.str.lower(); dd["bl"] = dd.b.str.lower()
    dd = dd[dd.al.isin(known) & dd.bl.isin(known)].reset_index(drop=True)
    dd["y"] = (dd.Level == "Major").astype(int)
    drugs = sorted(set(dd.al) | set(dd.bl))

    fda = {k.strip().lower(): v for k, v in json.load(open(ROOT / "data/external/fda/fda_drug_enzyme.json")).items()}
    INH = {d: set(fda.get(d, {}).get("inhibits", [])) for d in drugs}
    SUB = {d: set(fda.get(d, {}).get("substrate_of", [])) for d in drugs}
    IND = {d: set(fda.get(d, {}).get("induces", [])) for d in drugs}
    gold = {d for d in drugs if INH[d] or SUB[d] or IND[d]}
    print(f"pairs={len(dd):,}  drugs={len(drugs)}  gold-CYP drugs={len(gold)}", flush=True)

    al = dd.al.values; bl = dd.bl.values
    both_gold = np.array([a in gold and b in gold for a, b in zip(al, bl)])
    directional = np.array([bool(INH[a] & SUB[b]) or bool(INH[b] & SUB[a]) for a, b in zip(al, bl)])

    g = dd[both_gold].copy()
    d_mask = directional[both_gold]
    def rate(m):
        yy = g.y.values[m]
        return int(m.sum()), int(yy.sum()), (yy.mean() if len(yy) else float("nan"))
    nd, kd, rd = rate(d_mask)          # directional
    nn, kn, rn = rate(~d_mask)         # non-directional (both gold)
    base = dd.y.mean()

    print(f"\nWithin gold-CYP drug set ({int(both_gold.sum()):,} both-gold pairs):")
    print(f"  DIRECTIONAL (inhibitor->substrate) : n={nd:4d}  Major={kd:3d}  P(Major)={rd:.3f}")
    print(f"  NON-DIRECTIONAL (both gold, no mech): n={nn:4d}  Major={kn:3d}  P(Major)={rn:.3f}")
    print(f"  (overall DDInter base P(Major)     : {base:.3f})")

    if nd and nn:
        # 2x2: directional vs non-directional (both gold) x Major vs not
        table = [[kd, nd - kd], [kn, nn - kn]]
        orr, p = fisher_exact(table, alternative="greater")
        print(f"\n  directional vs non-directional (both gold):  OR={orr:.2f}  Fisher one-sided p={p:.4f}")
        if p < 0.05 and rd > rn:
            print("  => REAL directional-mechanism effect: higher Major rate is NOT explained by drug fame.")
        else:
            print("  => NOT separable from drug-prominence confound at this sample size"
                  f" (directional {rd:.3f} vs non-directional {rn:.3f}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
