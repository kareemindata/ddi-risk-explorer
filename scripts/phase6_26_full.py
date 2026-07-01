#!/usr/bin/env python
"""Phase 6.26 — FULL integration: chemistry + descriptors + targets + pathways + PPI-network + QT, together.

Kareem's directive: fuse ALL the data into one representation. On clean DrugBank rare-type prediction,
drug-disjoint cold, 10 seeds, drugs with all biology layers:
  structure        : Morgan fingerprint pair
  full             : + descriptors + DGIdb targets + Reactome pathways + STRING PPI-proximity + QT flag
  full_shuffled    : + the same non-structure layers shuffled across drugs (specificity control)
DELTA (full - structure) and (full - shuffled). Out -> .../full_integration.json
"""
from __future__ import annotations
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import average_precision_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314,
         17, 271, 828, 555, 909, 333, 646, 121, 484, 737]
RARE_MAX, NEG_RATIO, TOPK = 128, 2, 200
DESCS = [Descriptors.MolWt, Descriptors.TPSA, Descriptors.MolLogP, Descriptors.NumHDonors,
         Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds, Descriptors.RingCount,
         Descriptors.NumAromaticRings, Descriptors.FractionCSP3, Descriptors.NumHeteroatoms]


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


class MLP(nn.Module):
    def __init__(self, fin, nout, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU())
        self.head = nn.Linear(h, nout)

    def forward(self, x):
        return self.head(self.net(x))


def train(X, Y, dev, epochs=40):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    net = MLP(X.shape[1], Y.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, 4096):
            bi = idx[s:s + 4096]; opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval(); return net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dpw = {d: set(v) for d, v in json.load(open(ROOT / "data/external/reactome/drugbank_drug_pathways.json")).items()}
    dbt = {d: set(v) for d, v in json.load(open(ROOT / "data/external/string/drugbank_drug_targets.json")).items()}
    adj = {g: set(v) for g, v in json.load(open(ROOT / "data/external/string/gene_adj.json")).items()}
    # QT + target60 via InChIKey crosswalk to our drugs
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
    didx = {d: i for i, d in enumerate(drugs)}
    mols = [Chem.MolFromSmiles(sm[d]) for d in drugs]
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024), np.float32) for m in mols])
    DEm = np.stack([np.array([f(m) for f in DESCS], np.float32) for m in mols]); DEm = (DEm - DEm.mean(0)) / (DEm.std(0) + 1e-6)
    T60 = np.stack([ik2t60.get(ikey(sm[d]), np.zeros(tmat.shape[1], np.float32)) for d in drugs])
    QTm = np.array([[ik2qt.get(ikey(sm[d]), 0.0)] for d in drugs], np.float32)
    freq = Counter(p for d in drugs for p in dpw[d]); top = [p for p, _ in freq.most_common(TOPK)]; tj = {p: j for j, p in enumerate(top)}
    PROF = np.zeros((len(drugs), TOPK), np.float32)
    for i, d in enumerate(drugs):
        for p in dpw[d]:
            if p in tj:
                PROF[i, tj[p]] = 1.0
    TGsets = [dbt[d] for d in drugs]
    DRUGLVL = np.concatenate([DEm, T60, PROF, QTm], 1)                # non-structure drug-level views
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)} druglvl_dim={DRUGLVL.shape[1]}", flush=True)
    EMPTY = frozenset()

    def sp(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    def extra(a, b, DL, TGv):
        dl = np.concatenate([DL[a], DL[b], DL[a] * DL[b]], 1)
        ppi = np.zeros((len(a), 3), np.float32)
        for k, (i, j) in enumerate(zip(a, b)):
            Ta, Tb = TGv[i], TGv[j]
            cross = sum(len(adj.get(g, EMPTY) & Tb) for g in Ta)
            ppi[k] = [np.log1p(cross), len(Ta & Tb), cross / max(1, len(Ta) * len(Tb))]
        return np.concatenate([dl, ppi], 1).astype(np.float32)

    res = {k: [] for k in ["structure", "full", "shuffled", "d_full", "d_vs_shuf"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); shf = rng.permutation(len(drugs))
        DLsh = DRUGLVL[shf]; TGsh = [TGsets[k] for k in shf]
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
        atr = np.array([didx[p[0]] for p in tr_all]); btr = np.array([didx[p[1]] for p in tr_all])
        ate = np.array([didx[p[0]] for p in te_all]); bte = np.array([didx[p[1]] for p in te_all])
        S_tr, S_te = sp(atr, btr), sp(ate, bte)
        F_tr = np.concatenate([S_tr, extra(atr, btr, DRUGLVL, TGsets)], 1); F_te = np.concatenate([S_te, extra(ate, bte, DRUGLVL, TGsets)], 1)
        H_tr = np.concatenate([S_tr, extra(atr, btr, DLsh, TGsh)], 1); H_te = np.concatenate([S_te, extra(ate, bte, DLsh, TGsh)], 1)

        def ymat(pairs):
            Y = np.zeros((len(pairs), len(rare_t)), np.float32); tjj = {t: j for j, t in enumerate(rare_t)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tjj:
                        Y[i, tjj[t]] = 1
            return Y
        Ytr, Yte = ymat(tr_all), ymat(te_all); cols = np.where(Yte.sum(0) > 0)[0]

        def ap(Xtr, Xte):
            net = train(Xtr, Ytr, dev)
            with torch.no_grad():
                sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            return float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))
        a_s, a_f, a_h = ap(S_tr, S_te), ap(F_tr, F_te), ap(H_tr, H_te)
        res["structure"].append(a_s); res["full"].append(a_f); res["shuffled"].append(a_h)
        res["d_full"].append(a_f - a_s); res["d_vs_shuf"].append(a_f - a_h)
        print(f"  seed {seed}: structure={a_s:.4f} full={a_f:.4f} shuffled={a_h:.4f} | full-struct={a_f-a_s:+.4f} full-shuf={a_f-a_h:+.4f}", flush=True)
        (OUT / "full_integration_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "FULL integration (all layers), rare DrugBank, 20 seeds"},
           "rare_AP": {k: ci(res[k]) for k in ["structure", "full", "shuffled"]},
           "DELTA_full_over_structure": ci(res["d_full"]),
           "DELTA_full_vs_shuffled (specificity)": ci(res["d_vs_shuf"])}
    (OUT / "full_integration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
