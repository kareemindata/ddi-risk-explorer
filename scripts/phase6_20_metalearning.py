#!/usr/bin/env python
"""Phase 6.20 — META-LEARNING (prototypical few-shot): transfer the LEARNING PROCEDURE, not labels.

The user's strongest argument: transfer the "way of thinking", not labels/features. Prototypical networks
operationalize exactly that: meta-train an encoder on COMMON-type episodes so it learns to form a good
class prototype from FEW support examples, then apply that ability FEW-SHOT to rare types. If the
meta-learned ability transfers, rare-type AP beats a direct (non-meta) baseline.

Clean DrugBank, drug-disjoint cold, 10 seeds, pre-specified single comparison:
  meta_proto  : encoder meta-trained on common-type episodes, few-shot prototypes for rare types
  rare_direct : same-capacity MLP classifier trained directly on rare types (no meta)
DELTA = meta_proto - rare_direct on rare-type AP, bootstrap CI. excludes_0 positive => meta-transfer of
the learning procedure helps rare detection. Out -> .../metalearning.json
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from phase6_14_drugbank_clean_transfer import morgan, MLP, pair_feat, RARE_MAX, COMMON_MIN, NEG_RATIO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
EMB = 128


class Enc(nn.Module):
    def __init__(self, fin, h=256, e=EMB):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, e))

    def forward(self, x):
        return self.net(x)


def rare_direct_ap(Xtr, Ytr, Xte, Yte, cols, dev):
    Xt = torch.tensor(Xtr, device=dev); Yt = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    net = MLP(Xtr.shape[1], Ytr.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); n = Xtr.shape[0]; idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(40):
        rng.shuffle(idx)
        for s in range(0, n, 4096):
            bi = idx[s:s + 4096]; opt.zero_grad(); loss = lossf(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
    return float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))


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

    res = {"meta_proto": [], "rare_direct": [], "delta": []}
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
        trneg = add_neg(trp, trd, NEG_RATIO); tr_all = trp + trneg
        te_all = tep + add_neg(tep, ted, NEG_RATIO)

        def feats(pairs):
            a = np.array([didx[p[0]] for p in pairs]); b = np.array([didx[p[1]] for p in pairs]); return pair_feat(FPm, a, b)
        Xtr, Xte = feats(tr_all), feats(te_all)
        Xtr_t = torch.tensor(Xtr, device=dev); Xte_t = torch.tensor(Xte, device=dev)
        # per-type positive indices within tr_all
        tpos = {t: [] for t in types}
        for i, p in enumerate(tr_all):
            for t in pair_types.get(frozenset(p), ()):
                tpos[t].append(i)
        allidx = np.arange(len(tr_all))

        def ymat(pairs, tset):
            Y = np.zeros((len(pairs), len(tset)), np.float32); tj = {t: j for j, t in enumerate(tset)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Yte_rare = ymat(te_all, rare_t); cols = np.where(Yte_rare.sum(0) > 0)[0]
        Ytr_rare = ymat(tr_all, rare_t)

        # --- meta-train prototypical encoder on COMMON-type episodes ---
        enc = Enc(Xtr.shape[1]).to(dev); opt = torch.optim.Adam(enc.parameters(), 1e-3, weight_decay=1e-5)
        ctypes = [t for t in common_t if len(tpos[t]) >= 20]
        enc.train()
        for ep in range(1500):
            t = ctypes[rng.integers(len(ctypes))]
            P = np.array(tpos[t]); negpool = np.setdiff1d(allidx, P, assume_unique=False)
            sp = rng.choice(P, 5, replace=False); sn = rng.choice(negpool, 5, replace=False)
            qp = rng.choice(P, 10, replace=True); qn = rng.choice(negpool, 10, replace=False)
            e = enc(Xtr_t[np.concatenate([sp, sn, qp, qn])])
            es, en = e[:5], e[5:10]; eq = e[10:]
            proto = torch.stack([es.mean(0), en.mean(0)])               # [pos_proto, neg_proto]
            d = torch.cdist(eq, proto)                                  # (20, 2) distances
            logits = -d
            yq = torch.tensor([0] * 10 + [1] * 10, device=dev)          # 0=pos class, 1=neg class
            loss = F.cross_entropy(logits, yq)
            opt.zero_grad(); loss.backward(); opt.step()
        enc.eval()
        # --- meta-test few-shot on RARE types ---
        with torch.no_grad():
            Etr = enc(Xtr_t); Ete = enc(Xte_t)
        sc = np.zeros_like(Yte_rare)
        for j, t in enumerate(rare_t):
            P = np.array(tpos[t])
            if len(P) < 2:
                continue
            negpool = np.setdiff1d(allidx, P)
            sn = rng.choice(negpool, min(len(negpool), 10 * len(P)), replace=False)
            with torch.no_grad():
                pp = Etr[P].mean(0); pn = Etr[sn].mean(0)
                dpos = ((Ete - pp) ** 2).sum(1); dneg = ((Ete - pn) ** 2).sum(1)
                sc[:, j] = (dneg - dpos).cpu().numpy()                  # higher => closer to pos prototype
        ap_meta = float(np.mean([average_precision_score(Yte_rare[:, c], sc[:, c]) for c in cols]))
        ap_direct = rare_direct_ap(Xtr, Ytr_rare, Xte, Yte_rare, cols, dev)
        res["meta_proto"].append(ap_meta); res["rare_direct"].append(ap_direct); res["delta"].append(ap_meta - ap_direct)
        print(f"  seed {seed}: meta_proto={ap_meta:.4f} rare_direct={ap_direct:.4f} (delta={ap_meta-ap_direct:+.4f})", flush=True)
        (OUT / "metalearning_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "test": "prototypical meta-learning few-shot transfer, 10 seeds"},
           "rare_AP": {"meta_proto": ci(res["meta_proto"]), "rare_direct": ci(res["rare_direct"])},
           "DELTA_meta_minus_direct": ci(res["delta"])}
    (OUT / "metalearning.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
