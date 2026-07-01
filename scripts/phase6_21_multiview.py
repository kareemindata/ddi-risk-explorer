#!/usr/bin/env python
"""Phase 6.21 — MULTI-VIEW fusion: combine ALL drug knowledge we have into one rare-DDI predictor.

Kareem's point: we have a huge amount of data; stop testing one modality at a time -- FUSE everything.
Per-drug views (all non-leaky for the DrugBank outcome): Morgan fingerprint (chemistry) + RDKit
descriptors + DGIdb target profile (mechanism) + CredibleMeds QT-risk flag. Predict rare DrugBank
interaction types, drug-disjoint cold, 10 seeds. Controls to keep it honest:
  structure          : fingerprint only (baseline)
  fused              : fingerprint + descriptors + targets + QT-flag
  fused_shuffled     : same, but the non-structure views shuffled across drugs (specificity control)
DELTA (fused - structure) and (fused - fused_shuffled). excludes_0 positive + fused>shuffled =>
combining our data genuinely improves rare-DDI detection. Out -> .../multiview.json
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
from rdkit.Chem import Descriptors, AllChem
from sklearn.metrics import average_precision_score

from phase6_14_drugbank_clean_transfer import MLP, RARE_MAX, NEG_RATIO

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
DESCS = [Descriptors.MolWt, Descriptors.TPSA, Descriptors.MolLogP, Descriptors.NumHDonors,
         Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds, Descriptors.RingCount,
         Descriptors.NumAromaticRings, Descriptors.FractionCSP3, Descriptors.NumHeteroatoms]


def feats_of(smiles):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None, None
    fp = np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024), np.float32)
    d = np.array([f(m) for f in DESCS], np.float32)
    return fp, d


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


def train(X, Y, dev, epochs=40, lr=1e-3, bs=4096):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    net = MLP(X.shape[1], Y.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]; opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval(); return net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DGIdb targets + CredibleMeds via InChIKey crosswalk to OUR drugs
    z = np.load(ROOT / "data/external/dgidb/drug_target_top.npz", allow_pickle=True)
    tids = z["ids"].astype(str); tmat = z["matrix"].astype(np.float32); tridx = {r: i for i, r in enumerate(tids)}
    smo = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    ik2t = {}
    for r, s in zip(smo.rxnorm_id, smo.canonical_smiles.fillna(smo.smiles)):
        k = ikey(s)
        if k and r in tridx:
            ik2t[k] = tridx[r]
    cat = json.load(open(ROOT / "data/external/crediblemeds/our_drug_qt_category.json"))
    r2qt = {r: (1.0 if cat.get(r) in ("KR", "PR") else 0.5 if cat.get(r) in ("CR", "SR") else 0.0) for r in smo.rxnorm_id}
    ik2qt = {}
    for r, s in zip(smo.rxnorm_id, smo.canonical_smiles.fillna(smo.smiles)):
        k = ikey(s)
        if k:
            ik2qt[k] = r2qt.get(r, 0.0)

    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    FP, DE, TG, QT = {}, {}, {}, {}
    for d, smi in sm.items():
        fp, de = feats_of(smi)
        if fp is None:
            continue
        k = ikey(smi)
        FP[d] = fp; DE[d] = de
        TG[d] = tmat[ik2t[k]] if k in ik2t else np.zeros(tmat.shape[1], np.float32)
        QT[d] = np.array([ik2qt.get(k, 0.0)], np.float32)
    drugs = sorted(FP); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([FP[d] for d in drugs]); TGm = np.stack([TG[d] for d in drugs])
    DEm = np.stack([DE[d] for d in drugs]); QTm = np.stack([QT[d] for d in drugs])
    DEm = (DEm - DEm.mean(0)) / (DEm.std(0) + 1e-6)
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)} with_targets={sum(1 for d in drugs if TG[d].any())} extra_dim={TGm.shape[1]+DEm.shape[1]+1}", flush=True)

    def pf(M, a, b):
        return np.concatenate([M[a], M[b], M[a] * M[b]], 1).astype(np.float32)

    res = {k: [] for k in ["structure", "fused", "fused_shuffled", "d_fused", "d_vs_shuf"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sh = rng.permutation(len(drugs))                              # shuffle non-structure views
        EXTRA = np.concatenate([TGm, DEm, QTm], 1); EXTRAsh = EXTRA[sh]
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
        S_tr, S_te = pf(FPm, atr, btr), pf(FPm, ate, bte)
        F_tr = np.concatenate([S_tr, pf(EXTRA, atr, btr)], 1); F_te = np.concatenate([S_te, pf(EXTRA, ate, bte)], 1)
        H_tr = np.concatenate([S_tr, pf(EXTRAsh, atr, btr)], 1); H_te = np.concatenate([S_te, pf(EXTRAsh, ate, bte)], 1)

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
        a_s, a_f, a_h = ap(S_tr, S_te), ap(F_tr, F_te), ap(H_tr, H_te)
        res["structure"].append(a_s); res["fused"].append(a_f); res["fused_shuffled"].append(a_h)
        res["d_fused"].append(a_f - a_s); res["d_vs_shuf"].append(a_f - a_h)
        print(f"  seed {seed}: structure={a_s:.4f} fused={a_f:.4f} fused_shuffled={a_h:.4f} | fused-struct={a_f-a_s:+.4f} fused-shuf={a_f-a_h:+.4f}", flush=True)
        (OUT / "multiview_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "multi-view fusion of all drug knowledge, rare DrugBank, 10 seeds"},
           "rare_AP": {k: ci(res[k]) for k in ["structure", "fused", "fused_shuffled"]},
           "DELTA_fused_over_structure": ci(res["d_fused"]),
           "DELTA_fused_vs_shuffled (specificity)": ci(res["d_vs_shuf"])}
    (OUT / "multiview.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
