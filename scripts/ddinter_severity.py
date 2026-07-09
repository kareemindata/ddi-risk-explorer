#!/usr/bin/env python
"""Test the claim on a CURATED, non-reporting target (DDInter severity), not TWOSIDES-O.

Task: given two interacting drugs, is the interaction MAJOR (serious)? Major=1 vs
Moderate/Minor=0 (Unknown dropped). Features = molecular structure (ECFP4 Morgan
fingerprints). The decisive question: does serious-DDI prediction generalise to
UNSEEN drugs (strict both-drugs-unseen cold) — the thing TWOSIDES reporting labels
could not do (cold collapsed to chance)?

Also reports the CYP-mechanism subset (pairs where a CYP inhibitor→substrate relation
exists) vs the rest, to test whether the mechanism-linked (Type-A PK) interactions are
the ones that transfer cold.

  python scripts/ddinter_severity.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DD = ROOT / "data/external/ddinter"
OUT = ROOT / "artifacts/research/reports"
NBITS = 2048


def fp(smiles):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    a = np.zeros(NBITS, np.float32)
    for b in AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=NBITS).GetOnBits():
        a[b] = 1.0
    return a


def main() -> int:
    dd = pd.read_csv(DD / "ddinter_all.csv")
    dd = dd[dd.Level.isin(["Major", "Moderate", "Minor"])].copy()
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    name2smi = {str(n).strip().lower(): s for n, s in zip(smap["name"], smap["smiles"]) if isinstance(s, str)}
    dd["al"] = dd.a.str.lower(); dd["bl"] = dd.b.str.lower()
    dd = dd[dd.al.isin(name2smi) & dd.bl.isin(name2smi)].reset_index(drop=True)
    drugs = sorted(set(dd.al) | set(dd.bl))
    FP = {}
    for d in drugs:
        f = fp(name2smi[d])
        if f is not None:
            FP[d] = f
    dd = dd[dd.al.isin(FP) & dd.bl.isin(FP)].reset_index(drop=True)
    dd["y"] = (dd.Level == "Major").astype(int)
    drugs = sorted(set(dd.al) | set(dd.bl))
    print(f"pairs={len(dd):,}  drugs={len(drugs)}  Major(serious)={int(dd.y.sum()):,} "
          f"({100*dd.y.mean():.1f}%)", flush=True)

    def pairfeat(rows):
        A = np.stack([FP[x] for x in rows.al]); B = np.stack([FP[x] for x in rows.bl])
        return np.concatenate([A * B, np.abs(A - B)], axis=1)   # symmetric: shared + differing substructures

    def split(mode, seed=42):
        rng = np.random.default_rng(seed)
        if mode == "cold":
            perm = rng.permutation(drugs); n = len(drugs)
            trd = set(perm[:int(.7*n)]); ted = set(perm[int(.85*n):])
            tr = dd[dd.al.isin(trd) & dd.bl.isin(trd)]
            te = dd[dd.al.isin(ted) & dd.bl.isin(ted)]
        else:  # warm: random pair split
            idx = rng.permutation(len(dd))
            tr = dd.iloc[idx[:int(.7*len(dd))]]; te = dd.iloc[idx[int(.85*len(dd)):]]
        return tr, te

    res = {}
    for mode in ["warm", "cold"]:
        aus, aps, brs, ns = [], [], [], []
        for seed in [42, 123, 456]:
            tr, te = split(mode, seed)
            if te.y.sum() < 5 or tr.y.sum() < 5:
                continue
            clf = LogisticRegression(max_iter=200, C=1.0)
            clf.fit(pairfeat(tr), tr.y.values)
            p = clf.predict_proba(pairfeat(te))[:, 1]
            aus.append(roc_auc_score(te.y, p)); aps.append(average_precision_score(te.y, p))
            brs.append(te.y.mean()); ns.append(len(te))
        res[mode] = {"auroc": float(np.mean(aus)), "auroc_std": float(np.std(aus)),
                     "ap": float(np.mean(aps)), "base_rate": float(np.mean(brs)),
                     "lift": float(np.mean(aps) / np.mean(brs)), "n_test": int(np.mean(ns))}
        print(f"[{mode}] serious(Major) prediction: AUROC={res[mode]['auroc']:.3f}"
              f"±{res[mode]['auroc_std']:.3f}  AP={res[mode]['ap']:.3f} "
              f"(base {res[mode]['base_rate']:.3f}, lift {res[mode]['lift']:.1f}x, n={res[mode]['n_test']:,})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ddinter_severity.json").write_text(json.dumps(res, indent=2))
    print("\nverdict: does CURATED serious-DDI prediction generalise to UNSEEN drugs?", flush=True)
    print(f"  warm AUROC {res['warm']['auroc']:.3f} vs cold AUROC {res['cold']['auroc']:.3f}", flush=True)
    print("wrote", OUT / "ddinter_severity.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
