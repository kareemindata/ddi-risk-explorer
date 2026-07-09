#!/usr/bin/env python
"""Exhaustive closure on the CYP-mechanism claim, using GOLD clinical CYP roles
(FDA table, name-matched) instead of noisy TDC-QSAR, and adding the enrichment test
that should have come first:

  Q1 (enrichment): are CYP-inhibitor->substrate pairs ENRICHED for Major (serious)
      severity vs the base rate? (does the mechanism correlate with severity AT ALL?)
      -- done for BOTH gold (FDA) and TDC-QSAR flags.
  Q2 (cold): if enough gold-CYP-mechanism pairs, is that subset predictable cold?

If Q1 shows no enrichment, the mechanism doesn't even track severity and the claim is
dead regardless of transfer. If Q1 shows enrichment but Q2 is chance, the mechanism is
real but not learnable for novel drugs.

  python scripts/ddinter_gold_cyp.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
DD = ROOT / "data/external/ddinter"
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]


def ikey(s):
    m = Chem.MolFromSmiles(str(s))
    try:
        return Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        return None


def enrich(dd, mech, label):
    n = int(mech.sum())
    if n == 0:
        print(f"  [{label}] no mechanism-positive pairs"); return
    maj_mech = dd.y[mech].mean(); maj_base = dd.y.mean()
    # odds ratio
    a = int((dd.y & mech).sum()); b = int((~dd.y & mech).sum())
    c = int((dd.y & ~mech).sum()); d = int((~dd.y & ~mech).sum())
    orr = (a * d) / max(1, (b * c))
    print(f"  [{label}] mech+ pairs={n:,} | P(Major|mech+)={maj_mech:.3f} vs base {maj_base:.3f} "
          f"| enrichment {maj_mech/maj_base:.2f}x | odds ratio {orr:.2f}", flush=True)


def main() -> int:
    dd = pd.read_csv(DD / "ddinter_all.csv")
    dd = dd[dd.Level.isin(["Major", "Moderate", "Minor"])].copy()
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    name2smi = {str(n).strip().lower(): s for n, s in zip(smap["name"], smap["smiles"]) if isinstance(s, str)}
    dd["al"] = dd.a.str.lower(); dd["bl"] = dd.b.str.lower()
    dd = dd[dd.al.isin(name2smi) & dd.bl.isin(name2smi)].reset_index(drop=True)
    dd["y"] = (dd.Level == "Major").astype(int)
    drugs = sorted(set(dd.al) | set(dd.bl))

    # GOLD FDA CYP roles (name-keyed)
    fda = json.load(open(ROOT / "data/external/fda/fda_drug_enzyme.json"))
    fda = {k.strip().lower(): v for k, v in fda.items()}
    gINH, gSUB = {}, {}
    for d in drugs:
        rec = fda.get(d, {})
        gINH[d] = np.array([1.0 if c in rec.get("inhibits", []) else 0 for c in CYPS], np.float32)
        gSUB[d] = np.array([1.0 if c in rec.get("substrate_of", []) else 0 for c in CYPS], np.float32)
    gold_drugs = [d for d in drugs if gINH[d].any() or gSUB[d].any()]
    print(f"pairs={len(dd):,} drugs={len(drugs)} | drugs with GOLD FDA CYP role: {len(gold_drugs)}", flush=True)

    # TDC QSAR CYP roles (inchikey-keyed) for comparison
    tinh = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    tsub = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    tINH, tSUB = {}, {}
    for d in drugs:
        ik = ikey(name2smi[d])
        tINH[d] = np.array([tinh[c].get(ik, 0) for c in CYPS], np.float32) if ik else np.zeros(5, np.float32)
        tSUB[d] = np.array([tsub[c].get(ik, 0) for c in CYPS], np.float32) if ik else np.zeros(5, np.float32)

    def mech_flag(INH, SUB):
        Ia = np.stack([INH[x] for x in dd.al]); Sa = np.stack([SUB[x] for x in dd.al])
        Ib = np.stack([INH[x] for x in dd.bl]); Sb = np.stack([SUB[x] for x in dd.bl])
        return (np.maximum(Ia * Sb, Ib * Sa).sum(1) > 0)

    print("\nQ1 — does the CYP inhibitor->substrate mechanism ENRICH for Major (serious) severity?")
    enrich(dd, mech_flag(gINH, gSUB), "GOLD (FDA clinical)")
    enrich(dd, mech_flag(tINH, tSUB), "TDC-QSAR")
    # also: any gold CYP role on either drug (broader)
    anyg = np.array([gINH[x].any() or gSUB[x].any() for x in dd.al]) | \
           np.array([gINH[x].any() or gSUB[x].any() for x in dd.bl])
    enrich(dd, anyg, "either drug has ANY gold CYP role (broad)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
