#!/usr/bin/env python
"""Phase 6.27 — different MODEL class: gradient boosting (trees) on fused features vs MLP redundancy.

MLP+concat showed biology is real but redundant with chemistry. Tree models (HistGradientBoosting) often
extract tabular/mixed features differently. Same fused DrugBank rare-DDI task, drug-disjoint cold, 10
seeds:
  structure : compact fingerprint pair
  full      : + descriptors + targets + pathways + PPI-proximity + QT
DELTA (full - structure) rare AP with GBM. Out -> .../gbm.json
"""
from __future__ import annotations
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
RARE_MAX, NEG_RATIO, TOPK, NB = 128, 2, 100, 256
DESCS = [Descriptors.MolWt, Descriptors.TPSA, Descriptors.MolLogP, Descriptors.NumHDonors,
         Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds, Descriptors.RingCount,
         Descriptors.NumAromaticRings, Descriptors.FractionCSP3, Descriptors.NumHeteroatoms]


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dpw = {d: set(v) for d, v in json.load(open(ROOT / "data/external/reactome/drugbank_drug_pathways.json")).items()}
    dbt = {d: set(v) for d, v in json.load(open(ROOT / "data/external/string/drugbank_drug_targets.json")).items()}
    adj = {g: set(v) for g, v in json.load(open(ROOT / "data/external/string/gene_adj.json")).items()}
    z = np.load(ROOT / "data/external/dgidb/drug_target_top.npz", allow_pickle=True)
    tmat = z["matrix"].astype(np.float32); tridx = {r: i for i, r in enumerate(z["ids"].astype(str))}
    cat = json.load(open(ROOT / "data/external/crediblemeds/our_drug_qt_category.json"))
    smo = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    ik2t60, ik2qt = {}, {}
    for r, s in zip(smo.rxnorm_id, smo.canonical_smiles.fillna(smo.smiles)):
        k = ikey(s)
        if not k:
            continue
        if r in tridx:
            ik2t60[k] = tmat[tridx[r]]
        ik2qt[k] = 1.0 if cat.get(r) in ("KR", "PR") else 0.5 if cat.get(r) in ("CR", "SR") else 0.0
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    drugs = [d for d in sorted(dpw) if d in dbt and d in sm and Chem.MolFromSmiles(sm[d]) is not None]
    didx = {d: i for i, d in enumerate(drugs)}; mols = [Chem.MolFromSmiles(sm[d]) for d in drugs]
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=NB), np.float32) for m in mols])
    DEm = np.stack([np.array([f(m) for f in DESCS], np.float32) for m in mols])
    T60 = np.stack([ik2t60.get(ikey(sm[d]), np.zeros(tmat.shape[1], np.float32)) for d in drugs])
    QTm = np.array([[ik2qt.get(ikey(sm[d]), 0.0)] for d in drugs], np.float32)
    freq = Counter(p for d in drugs for p in dpw[d]); top = [p for p, _ in freq.most_common(TOPK)]; tj = {p: j for j, p in enumerate(top)}
    PROF = np.zeros((len(drugs), TOPK), np.float32)
    for i, d in enumerate(drugs):
        for p in dpw[d]:
            if p in tj:
                PROF[i, tj[p]] = 1.0
    TGsets = [dbt[d] for d in drugs]; EMPTY = frozenset()
    DL = np.concatenate([DEm, T60, PROF, QTm], 1)
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)}", flush=True)

    def sp(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1)

    def bio(a, b):
        dl = np.concatenate([DL[a], DL[b], DL[a] * DL[b]], 1)
        ppi = np.zeros((len(a), 3), np.float32)
        for k, (i, j) in enumerate(zip(a, b)):
            Ta, Tb = TGsets[i], TGsets[j]; cross = sum(len(adj.get(g, EMPTY) & Tb) for g in Ta)
            ppi[k] = [np.log1p(cross), len(Ta & Tb), cross / max(1, len(Ta) * len(Tb))]
        return np.concatenate([dl, ppi], 1)

    res = {"structure": [], "full": [], "delta": []}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); perm = rng.permutation(drugs); cut = int(0.7 * len(perm))
        trd, ted = set(perm[:cut]), set(perm[cut:])
        trp = [p for p in pos_pairs if p[0] in trd and p[1] in trd]
        tep = [p for p in pos_pairs if p[0] in ted and p[1] in ted]

        def add_neg(pairs, drugset, k):
            ds = np.array(list(drugset)); have = set(map(frozenset, pairs)); need = k * len(pairs); neg = []
            while len(neg) < need:
                aa = ds[rng.integers(0, len(ds), need)]; bb = ds[rng.integers(0, len(ds), need)]
                for a, b in zip(aa, bb):
                    if a != b and frozenset((a, b)) not in have:
                        neg.append((a, b))
                        if len(neg) >= need:
                            break
            return neg
        tr_all = trp + add_neg(trp, trd, NEG_RATIO); te_all = tep + add_neg(tep, ted, NEG_RATIO)
        atr = np.array([didx[p[0]] for p in tr_all]); btr = np.array([didx[p[1]] for p in tr_all])
        ate = np.array([didx[p[0]] for p in te_all]); bte = np.array([didx[p[1]] for p in te_all])
        S_tr, S_te = sp(atr, btr), sp(ate, bte)
        B_tr, B_te = bio(atr, btr), bio(ate, bte)
        F_tr, F_te = np.concatenate([S_tr, B_tr], 1), np.concatenate([S_te, B_te], 1)

        def ymat(pairs):
            Y = np.zeros((len(pairs), len(rare_t)), np.float32); tjj = {t: j for j, t in enumerate(rare_t)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tjj:
                        Y[i, tjj[t]] = 1
            return Y
        Ytr, Yte = ymat(tr_all), ymat(te_all); cols = np.where(Yte.sum(0) > 0)[0]

        def ap_gbm(Xtr, Xte):
            aps = []
            for c in cols:
                if Ytr[:, c].sum() < 3:
                    continue
                m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_depth=6,
                                                   class_weight="balanced", early_stopping=True, random_state=0)
                m.fit(Xtr, Ytr[:, c]); aps.append(average_precision_score(Yte[:, c], m.predict_proba(Xte)[:, 1]))
            return float(np.mean(aps))
        a_s, a_f = ap_gbm(S_tr, S_te), ap_gbm(F_tr, F_te)
        res["structure"].append(a_s); res["full"].append(a_f); res["delta"].append(a_f - a_s)
        print(f"  seed {seed}: structure={a_s:.4f} full={a_f:.4f} (delta={a_f-a_s:+.4f})", flush=True)
        (OUT / "gbm_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "HistGradientBoosting fused vs structure, rare DrugBank, 10 seeds"},
           "rare_AP": {"structure": ci(res["structure"]), "full": ci(res["full"])},
           "DELTA_full_minus_structure": ci(res["delta"])}
    (OUT / "gbm.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
