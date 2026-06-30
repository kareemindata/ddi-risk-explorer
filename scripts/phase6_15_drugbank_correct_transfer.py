#!/usr/bin/env python
"""Phase 6.15 — STEELMAN: is common->rare transfer helpful on clean DrugBank when done CORRECTLY?

6.14 showed NAIVE joint training (common+rare) HURTS rare-type prediction vs rare-only. The claim is
"helps IF transferred correctly". This steelmans transfer with the principled recipes, on the same clean
DrugBank adjudicated DDI outcome, drug-disjoint cold split:
  rare_only          : encoder+heads trained on rare types only            (no transfer baseline)
  pretrain_finetune  : encoder pretrained on COMMON types, then full net fine-tuned on rare (fresh head)
  joint_rareweighted : joint common+rare, rare loss up-weighted 8x so common does not dominate
All evaluated on rare-type AP on unseen drug pairs; DELTA vs rare_only over 5 seeds, bootstrap CI.
excludes_0 positive for ANY principled recipe => transfer helps when done correctly (claim supported).
Out -> artifacts/research/phase6/drugbank_correct_transfer.json
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from phase6_14_drugbank_clean_transfer import morgan, MLP, pair_feat, RARE_MAX, COMMON_MIN, NEG_RATIO, SEEDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"


def train(X, Y, dev, epochs=40, lr=1e-3, bs=4096, init=None, rare_w=1.0):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200) * rare_w
    net = MLP(X.shape[1], Y.shape[1]).to(dev)
    if init is not None:
        net.net.load_state_dict(init.net.state_dict())     # warm-start encoder from pretrained
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = X.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]
            opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval(); return net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    FP = {d: f for d, f in ((d, morgan(s)) for d, s in sm.items()) if f is not None}
    drugs = sorted(FP); didx = {d: i for i, d in enumerate(drugs)}; FPm = np.stack([FP[d] for d in drugs])
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts()
    common_t = [t for t in types if tfreq[t] >= COMMON_MIN]; rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} common={len(common_t)} rare={len(rare_t)}", flush=True)

    res = {"rare_only": [], "pretrain_finetune": [], "joint_rareweighted": [],
           "d_pf": [], "d_jw": []}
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

        def feats(pairs):
            a = np.array([didx[p[0]] for p in pairs]); b = np.array([didx[p[1]] for p in pairs])
            return pair_feat(FPm, a, b)

        def ymat(pairs, tset):
            Y = np.zeros((len(pairs), len(tset)), np.float32); tj = {t: j for j, t in enumerate(tset)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Xtr, Xte = feats(tr_all), feats(te_all)
        Ytr_rare, Ytr_common, Yte_rare = ymat(tr_all, rare_t), ymat(tr_all, common_t), ymat(te_all, rare_t)
        rankable = Yte_rare.sum(0) > 0

        def rare_ap(net):
            with torch.no_grad():
                sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            cols = np.where(rankable)[0]
            return float(np.mean([average_precision_score(Yte_rare[:, c], sc[:, c]) for c in cols]))

        net_rare = train(Xtr, Ytr_rare, dev)
        net_common = train(Xtr, Ytr_common, dev)
        net_pf = train(Xtr, Ytr_rare, dev, init=net_common)               # warm-start encoder, finetune on rare
        # joint rare-weighted: build common+rare label matrix, up-weight rare columns
        Ytr_join = np.concatenate([Ytr_common, Ytr_rare], 1)
        rw = np.ones(Ytr_join.shape[1], np.float32); rw[len(common_t):] = 8.0
        net_jw = train(Xtr, Ytr_join, dev, rare_w=torch.tensor(rw, device=dev))
        # eval rare cols for the joint model
        with torch.no_grad():
            sc_j = net_jw(torch.tensor(Xte, device=dev)).cpu().numpy()[:, len(common_t):]
        cols = np.where(rankable)[0]
        ap_ro = rare_ap(net_rare); ap_pf = rare_ap(net_pf)
        ap_jw = float(np.mean([average_precision_score(Yte_rare[:, c], sc_j[:, c]) for c in cols]))
        res["rare_only"].append(ap_ro); res["pretrain_finetune"].append(ap_pf); res["joint_rareweighted"].append(ap_jw)
        res["d_pf"].append(ap_pf - ap_ro); res["d_jw"].append(ap_jw - ap_ro)
        print(f"  seed {seed}: rare_only={ap_ro:.4f} pretrain_finetune={ap_pf:.4f} joint_rw={ap_jw:.4f}", flush=True)
        (OUT / "drugbank_correct_transfer_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)],
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "outcome": "DrugBank adjudicated DDI (clean); steelman transfer recipes"},
           "rare_AP": {k: ci(res[k]) for k in ["rare_only", "pretrain_finetune", "joint_rareweighted"]},
           "DELTA_vs_rare_only": {"pretrain_finetune": ci(res["d_pf"]), "joint_rareweighted": ci(res["d_jw"])}}
    (OUT / "drugbank_correct_transfer.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
