#!/usr/bin/env python
"""Phase 6.18 — does TARGET-mechanism signal help rare DDI prediction beyond chemistry? (clean DrugBank)

The user's mechanism bet, operationalized at the PROTEIN-TARGET level (DGIdb drug->target profiles, 60
top targets), not chemistry. On clean DrugBank DDIs, drug-disjoint cold, internally controlled (same
outcome/eval, only the FEATURES vary):
  structure        : Morgan fingerprint pair                        (chemistry baseline)
  target           : drug target-profile pair                       (mechanism only)
  structure+target : both                                            (does mechanism ADD to chemistry?)
DELTA (structure+target) - structure on rare-type AP over seeds, bootstrap CI. excludes_0 positive =>
target-mechanism adds rare-predictive signal beyond chemistry. Out -> .../target_mechanism.json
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

from phase6_14_drugbank_clean_transfer import morgan, MLP, RARE_MAX, NEG_RATIO, SEEDS

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def train(X, Y, dev, epochs=40, lr=1e-3, bs=4096):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    net = MLP(X.shape[1], Y.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]; opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval(); return net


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
        if f is not None and k in ik2t:                     # require BOTH fingerprint and target profile
            FP[d] = f; TG[d] = tmat[ik2t[k]]
    drugs = sorted(FP); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([FP[d] for d in drugs]); TGm = np.stack([TG[d] for d in drugs])
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs(with fp+target)={len(drugs)} rare_types={len(rare_t)} target_density={float((TGm>0).mean()):.3f}", flush=True)

    def pf_struct(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    def pf_target(a, b):
        return np.concatenate([TGm[a], TGm[b], TGm[a] * TGm[b]], 1).astype(np.float32)

    res = {"structure": [], "target": [], "structure_target": [], "d_target_add": []}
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
        ia = lambda P: np.array([didx[p[0]] for p in P]); ib = lambda P: np.array([didx[p[1]] for p in P])
        atr, btr, ate, bte = ia(tr_all), ib(tr_all), ia(te_all), ib(te_all)
        S_tr, S_te = pf_struct(atr, btr), pf_struct(ate, bte)
        T_tr, T_te = pf_target(atr, btr), pf_target(ate, bte)
        ST_tr, ST_te = np.concatenate([S_tr, T_tr], 1), np.concatenate([S_te, T_te], 1)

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
        a_s, a_t, a_st = ap(S_tr, S_te), ap(T_tr, T_te), ap(ST_tr, ST_te)
        res["structure"].append(a_s); res["target"].append(a_t); res["structure_target"].append(a_st)
        res["d_target_add"].append(a_st - a_s)
        print(f"  seed {seed}: structure={a_s:.4f} target={a_t:.4f} structure+target={a_st:.4f} (add={a_st-a_s:+.4f})", flush=True)
        (OUT / "target_mechanism_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)],
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "outcome": "DrugBank clean; target-mechanism (DGIdb) features"},
           "rare_AP": {k: ci(res[k]) for k in ["structure", "target", "structure_target"]},
           "DELTA_target_adds_over_structure": ci(res["d_target_add"])}
    (OUT / "target_mechanism.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
