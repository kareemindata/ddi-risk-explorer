#!/usr/bin/env python
"""Does the CYP/PK MECHANISM carry the cold signal for serious DDIs (the claim)?

On DDInter (curated severity), for the serious-DDI (Major vs Moderate/Minor) task under
strict both-drugs-unseen cold:
  (1) structure-only        (ECFP4 fingerprints)                 -- baseline
  (2) structure + CYP       (add directional CYP inhibitor->substrate features)
  (3) cold AUROC on the CYP-MECHANISM-positive subset vs the rest

CYP profiles per drug come from SMILES -> InChIKey -> TDC CYP inhibitor/substrate
models (same source as the repo's enzyme layer). If mechanism is what generalises,
(2) > (1) cold, and the CYP-positive subset is more predictable cold.

  python scripts/ddinter_cyp.py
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
DD = ROOT / "data/external/ddinter"
OUT = ROOT / "artifacts/research/reports"
NBITS = 1024
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    a = np.zeros(NBITS, np.float32)
    for b in AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=NBITS).GetOnBits():
        a[b] = 1.0
    return a


def inchikey14(s):
    m = Chem.MolFromSmiles(str(s))
    try:
        return Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        return None


def main() -> int:
    dd = pd.read_csv(DD / "ddinter_all.csv")
    dd = dd[dd.Level.isin(["Major", "Moderate", "Minor"])].copy()
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    name2smi = {str(n).strip().lower(): s for n, s in zip(smap["name"], smap["smiles"]) if isinstance(s, str)}
    dd["al"] = dd.a.str.lower(); dd["bl"] = dd.b.str.lower()
    dd = dd[dd.al.isin(name2smi) & dd.bl.isin(name2smi)].reset_index(drop=True)
    drugs = sorted(set(dd.al) | set(dd.bl))

    tdc_inh = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    tdc_sub = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    FP, INH, SUB = {}, {}, {}
    for d in drugs:
        f = fp(name2smi[d])
        if f is None:
            continue
        FP[d] = f
        ik = inchikey14(name2smi[d])
        INH[d] = np.array([tdc_inh[c].get(ik, 0) for c in CYPS], np.float32) if ik else np.zeros(5, np.float32)
        SUB[d] = np.array([tdc_sub[c].get(ik, 0) for c in CYPS], np.float32) if ik else np.zeros(5, np.float32)
    dd = dd[dd.al.isin(FP) & dd.bl.isin(FP)].reset_index(drop=True)
    dd["y"] = (dd.Level == "Major").astype(int)
    drugs = sorted(set(dd.al) | set(dd.bl))

    def cyp_pair(rows):
        Ia = np.stack([INH[x] for x in rows.al]); Sa = np.stack([SUB[x] for x in rows.al])
        Ib = np.stack([INH[x] for x in rows.bl]); Sb = np.stack([SUB[x] for x in rows.bl])
        ab = Ia * Sb; ba = Ib * Sa                        # directional inhibitor->substrate per CYP
        return np.concatenate([ab, ba, Ia * Ib, Sa * Sb], axis=1)   # 20 features
    dd["cyp_mech"] = (np.maximum((np.stack([INH[x] for x in dd.al]) * np.stack([SUB[x] for x in dd.bl])),
                                 (np.stack([INH[x] for x in dd.bl]) * np.stack([SUB[x] for x in dd.al]))).sum(1) > 0)
    print(f"pairs={len(dd):,} drugs={len(drugs)} Major={int(dd.y.sum()):,} | "
          f"CYP-mechanism-positive pairs={int(dd.cyp_mech.sum()):,} ({100*dd.cyp_mech.mean():.1f}%)", flush=True)

    def struct(rows):
        A = np.stack([FP[x] for x in rows.al]); B = np.stack([FP[x] for x in rows.bl])
        return np.concatenate([A * B, np.abs(A - B)], axis=1)

    def cold_split(seed):
        rng = np.random.default_rng(seed); perm = rng.permutation(drugs); n = len(drugs)
        trd = set(perm[:int(.7*n)]); ted = set(perm[int(.85*n):])
        return dd[dd.al.isin(trd) & dd.bl.isin(trd)], dd[dd.al.isin(ted) & dd.bl.isin(ted)]

    def score(tr, te, feat):
        clf = LogisticRegression(max_iter=200)
        clf.fit(feat(tr), tr.y.values)
        p = clf.predict_proba(feat(te))[:, 1]
        return roc_auc_score(te.y, p), average_precision_score(te.y, p)

    res = {}
    for name, feat in [("structure_only", struct),
                       ("structure+CYP", lambda r: np.concatenate([struct(r), cyp_pair(r)], 1))]:
        au, ap = [], []
        for s in [42, 123, 456]:
            tr, te = cold_split(s)
            if te.y.sum() < 5:
                continue
            a, p = score(tr, te, feat); au.append(a); ap.append(p)
        res[name] = {"cold_auroc": float(np.mean(au)), "cold_ap": float(np.mean(ap))}
        print(f"[cold] {name}: AUROC={res[name]['cold_auroc']:.3f} AP={res[name]['cold_ap']:.3f}", flush=True)

    # subset: CYP-mechanism-positive vs negative test pairs (structure model)
    subs = {}
    for s in [42, 123, 456]:
        tr, te = cold_split(s)
        clf = LogisticRegression(max_iter=200); clf.fit(struct(tr), tr.y.values)
        p = clf.predict_proba(struct(te))[:, 1]
        for tag, m in [("cyp_pos", te.cyp_mech.values), ("cyp_neg", ~te.cyp_mech.values)]:
            yy = te.y.values[m]
            if 5 < yy.sum() < len(yy):
                subs.setdefault(tag, []).append(roc_auc_score(yy, p[m]))
    for tag in ("cyp_pos", "cyp_neg"):
        if subs.get(tag):
            res[f"subset_{tag}_auroc"] = float(np.mean(subs[tag]))
            print(f"[cold subset] {tag}: AUROC={np.mean(subs[tag]):.3f} (n_seeds={len(subs[tag])})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ddinter_cyp.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "ddinter_cyp.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
