#!/usr/bin/env python
"""Phase 6.19 — is the 6.18 target-mechanism lift REAL (specific) or just more features? + 10 seeds.

6.18: structure+target beat structure on rare DrugBank DDIs (+0.016, 5 seeds, CI excludes 0). Stress-test
+ specificity control:
  structure
  structure + target           (real DGIdb drug->target profiles)
  structure + shuffled_target  (target rows permuted across drugs -> same dim/density, NO real signal)
10 seeds, clean DrugBank cold. Decisive: DELTA (real - shuffled). excludes_0 positive => the lift is a
GENUINE target-mechanism signal, not feature dimensionality. (Circularity caveat: DrugBank types are
partly target-rule-generated; documented in the finding.) Out -> .../target_control.json
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from sklearn.metrics import average_precision_score

from phase6_14_drugbank_clean_transfer import morgan, MLP, RARE_MAX, NEG_RATIO
from phase6_18_target_mechanism import ikey, train

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(ROOT / "data/external/dgidb/drug_target_top.npz", allow_pickle=True)
    tids = z["ids"].astype(str); tmat = z["matrix"].astype(np.float32); ridx = {r: i for i, r in enumerate(tids)}
    sm_our = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    ik2t = {}
    for r, s in zip(sm_our.rxnorm_id, sm_our.canonical_smiles.fillna(sm_our.smiles)):
        k = ikey(s)
        if k and r in ridx:
            ik2t[k] = ridx[r]
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    FP, TG = {}, {}
    for d, smi in sm.items():
        f = morgan(smi); k = ikey(smi)
        if f is not None and k in ik2t:
            FP[d] = f; TG[d] = tmat[ik2t[k]]
    drugs = sorted(FP); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([FP[d] for d in drugs]); TGm = np.stack([TG[d] for d in drugs])
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)}", flush=True)

    def tpair(M, a, b):
        return np.concatenate([M[a], M[b], M[a] * M[b]], 1).astype(np.float32)

    def spair(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    res = {k: [] for k in ["structure", "real", "shuffled", "d_real", "d_shuf", "d_real_vs_shuf"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        TGsh = TGm[rng.permutation(len(drugs))]                 # shuffle target profiles across drugs
        perm = rng.permutation(drugs); cut = int(0.7 * len(perm)); trd, ted = set(perm[:cut]), set(perm[cut:])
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
        ia = lambda P: np.array([didx[p[0]] for p in P]); ib = lambda P: np.array([didx[p[1]] for p in P])
        atr, btr, ate, bte = ia(tr_all), ib(tr_all), ia(te_all), ib(te_all)
        S_tr, S_te = spair(atr, btr), spair(ate, bte)
        ST_tr = np.concatenate([S_tr, tpair(TGm, atr, btr)], 1); ST_te = np.concatenate([S_te, tpair(TGm, ate, bte)], 1)
        SH_tr = np.concatenate([S_tr, tpair(TGsh, atr, btr)], 1); SH_te = np.concatenate([S_te, tpair(TGsh, ate, bte)], 1)

        def ymat(pairs):
            Y = np.zeros((len(pairs), len(rare_t)), np.float32); tj = {t: j for j, t in enumerate(rare_t)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Ytr, Yte = ymat(tr_all), ymat(te_all); cols = np.where(Yte.sum(0) > 0)[0]

        def ap(Xtr, Xte):
            net = train(Xtr, Ytr, dev)
            with torch.no_grad():
                sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            return float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))
        a_s = ap(S_tr, S_te); a_r = ap(ST_tr, ST_te); a_h = ap(SH_tr, SH_te)
        res["structure"].append(a_s); res["real"].append(a_r); res["shuffled"].append(a_h)
        res["d_real"].append(a_r - a_s); res["d_shuf"].append(a_h - a_s); res["d_real_vs_shuf"].append(a_r - a_h)
        print(f"  seed {seed}: struct={a_s:.4f} +real={a_r:.4f} +shuffled={a_h:.4f} | real-shuf={a_r-a_h:+.4f}", flush=True)
        (OUT / "target_control_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "test": "target-mechanism specificity (real vs shuffled), 10 seeds"},
           "DELTA_real_target_over_structure": ci(res["d_real"]),
           "DELTA_shuffled_target_over_structure": ci(res["d_shuf"]),
           "DELTA_real_vs_shuffled (specificity)": ci(res["d_real_vs_shuf"])}
    (OUT / "target_control.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
