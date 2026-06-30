#!/usr/bin/env python
"""Phase 6.14 — CLEAN common->rare transfer test on DrugBank adjudicated DDIs.

The clean test the prior phases lacked: DrugBank DDI (data/drugbank.tab) is curated/adjudicated (NOT
reporting-biased spontaneous reports), with 86 mechanism-typed relations spanning common (60k pairs) to
rare (<10 pairs). Self-contained (drug structure only) -> no TWOSIDES leakage.

Transfer is isolated by training-type-set, holding architecture + input + rare heads constant:
  MLP_all       : shared encoder trained on common+rare types        (common knowledge shapes encoder)
  MLP_rare_only : shared encoder trained on rare types only           (no common knowledge)
Both evaluated on the SAME rare-type heads, on drug-disjoint COLD test pairs (both drugs unseen).
  DELTA = AP(MLP_all) - AP(MLP_rare_only) on rare types.
  excludes_0 positive => common->rare transfer HELPS on a clean outcome (the claim, demonstrated).

Validity in a drug-disjoint cold split: encoder is trained ONLY on train-drug pairs; test drugs are
unseen; structure (fingerprint) generalizes. structure_logreg (per-type, no shared encoder) and degree
are reported as no-transfer / popularity references. Out -> artifacts/research/phase6/drugbank_transfer.json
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
from rdkit.Chem import AllChem
from sklearn.metrics import average_precision_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
RARE_MAX = 150      # types with < RARE_MAX positive pairs = rare
COMMON_MIN = 2000   # types with >= COMMON_MIN = common (the transfer source)
NEG_RATIO = 2       # negatives per positive pair
SEEDS = [42, 123, 456, 789, 1000]


def morgan(smiles, nb=1024):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=nb), np.float32)


class MLP(nn.Module):
    def __init__(self, fin, nout, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU())
        self.head = nn.Linear(h, nout)

    def forward(self, x):
        return self.head(self.net(x))


def train_mlp(X, Y, dev, epochs=40, lr=1e-3, bs=4096):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    net = MLP(X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0)
    net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]
            opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval()
    return net


def pair_feat(FP, a, b):
    fa, fb = FP[a], FP[b]
    return np.concatenate([fa, fb, fa * fb], 1).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = pd.read_csv(DB, sep="\t")
    db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    FP = {}
    for d, smi in sm.items():
        f = morgan(smi)
        if f is not None:
            FP[d] = f
    drugs = sorted(FP); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([FP[d] for d in drugs])
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)].copy()
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts()
    common_t = [t for t in types if tfreq[t] >= COMMON_MIN]
    rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    print(f"drugs={len(drugs)} types={len(types)} common={len(common_t)} rare={len(rare_t)} (rare pos pairs={int(tfreq[rare_t].sum())})", flush=True)
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]

    res = {"all_minus_rareonly": [], "all_rare_ap": [], "rareonly_rare_ap": [], "common_rare_ap": []}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(drugs); cut = int(0.7 * len(perm))
        trd = set(perm[:cut]); ted = set(perm[cut:])

        def split_pairs(pp):
            tr = [p for p in pp if p[0] in trd and p[1] in trd]
            te = [p for p in pp if p[0] in ted and p[1] in ted]
            return tr, te
        trp, tep = split_pairs(pos_pairs)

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
        trn = add_neg(trp, trd, NEG_RATIO); ten = add_neg(tep, ted, NEG_RATIO)
        tr_all = trp + trn; te_all = tep + ten

        def feats(pairs):
            a = np.array([didx[p[0]] for p in pairs]); b = np.array([didx[p[1]] for p in pairs])
            return pair_feat(FPm, a, b)
        Xtr, Xte = feats(tr_all), feats(te_all)

        def ymat(pairs, tset):
            Y = np.zeros((len(pairs), len(tset)), np.float32); tj = {t: j for j, t in enumerate(tset)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        rj = {t: j for j, t in enumerate(rare_t)}
        Ytr_all = ymat(tr_all, common_t + rare_t); Ytr_rare = ymat(tr_all, rare_t)
        Yte_rare = ymat(te_all, rare_t)
        rare_cols_in_all = [common_t.__len__() + rj[t] for t in rare_t]
        rankable = Yte_rare.sum(0) > 0

        def rare_ap(scores):
            cols = np.where(rankable)[0]
            return float(np.mean([average_precision_score(Yte_rare[:, c], scores[:, c]) for c in cols])) if len(cols) else np.nan

        net_all = train_mlp(Xtr, Ytr_all, dev)
        net_rare = train_mlp(Xtr, Ytr_rare, dev)
        with torch.no_grad():
            sc_all = net_all(torch.tensor(Xte, device=dev)).cpu().numpy()[:, rare_cols_in_all]
            sc_rare = net_rare(torch.tensor(Xte, device=dev)).cpu().numpy()
        ap_all, ap_rare = rare_ap(sc_all), rare_ap(sc_rare)
        # reference: common-only encoder -> rare linear probe (pure common->rare transfer; 256-dim, fast)
        from sklearn.linear_model import LogisticRegression
        Ytr_common = ymat(tr_all, common_t)
        net_common = train_mlp(Xtr, Ytr_common, dev)
        with torch.no_grad():
            rep_tr = net_common.net(torch.tensor(Xtr, device=dev)).cpu().numpy()
            rep_te = net_common.net(torch.tensor(Xte, device=dev)).cpu().numpy()
        sc_ct = np.zeros_like(Yte_rare)
        for j in range(len(rare_t)):
            if Ytr_rare[:, j].sum() >= 3:
                lr = LogisticRegression(max_iter=300, class_weight="balanced"); lr.fit(rep_tr, Ytr_rare[:, j])
                sc_ct[:, j] = lr.predict_proba(rep_te)[:, 1]
        ap_ct = rare_ap(sc_ct)

        res["all_rare_ap"].append(ap_all); res["rareonly_rare_ap"].append(ap_rare)
        res["all_minus_rareonly"].append(ap_all - ap_rare); res["common_rare_ap"].append(ap_ct)
        print(f"  seed {seed}: MLP_all={ap_all:.4f} MLP_rareonly={ap_rare:.4f} commonEnc->rare={ap_ct:.4f}", flush=True)
        (OUT / "drugbank_transfer_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)],
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "outcome": "DrugBank adjudicated DDI (clean), 86 typed relations",
                           "rare_types": len(rare_t), "common_types": len(common_t)},
           "rare_AP": {k: ci(res[k]) for k in ["all_rare_ap", "rareonly_rare_ap", "common_rare_ap"]},
           "TRANSFER_DELTA_all_minus_rareonly": ci(res["all_minus_rareonly"])}
    (OUT / "drugbank_transfer.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
