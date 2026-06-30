#!/usr/bin/env python
"""Phase 6.17 — robustness of the cooccur_aux positive (6.16): is selective auxiliary transfer real?

6.16 hinted that related-common types as DOWN-WEIGHTED AUXILIARY tasks help rare DDI prediction
(+0.011, CI lower bound +0.001 -- fragile, 1 of 3 conditions). This stress-tests it: 10 seeds, several
(topk, aux_weight) configs, on clean DrugBank, internally controlled (DELTA vs rare_only). A real effect
survives more seeds and is not specific to one config. Out -> artifacts/research/phase6/aux_robustness.json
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

from phase6_14_drugbank_clean_transfer import morgan, MLP, pair_feat, RARE_MAX, COMMON_MIN, NEG_RATIO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
CONFIGS = [("topk3_w0.3", 3, 0.3), ("topk5_w0.3", 5, 0.3), ("topk5_w0.5", 5, 0.5), ("topk8_w0.2", 8, 0.2)]


def train(X, Y, dev, aux_w=None, epochs=40, lr=1e-3, bs=4096):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    if aux_w is not None:
        pw = pw * torch.tensor(aux_w, device=dev)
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
    type_pairs = defaultdict(set)
    for fs, ts in pair_types.items():
        for t in ts:
            type_pairs[t].add(fs)

    def related_for(topk):
        rel = set()
        for r in rare_t:
            sims = sorted(common_t, key=lambda c: len(type_pairs[r] & type_pairs[c]) / max(1, len(type_pairs[r])), reverse=True)
            rel.update(sims[:topk])
        return sorted(rel)
    rel_cache = {tk: related_for(tk) for _, tk, _ in CONFIGS}
    print(f"common={len(common_t)} rare={len(rare_t)}", flush=True)

    res = {"rare_only": []}
    for name, _, _ in CONFIGS:
        res[name] = []; res["d_" + name] = []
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
            a = np.array([didx[p[0]] for p in pairs]); b = np.array([didx[p[1]] for p in pairs]); return pair_feat(FPm, a, b)

        def ymat(pairs, tset):
            Y = np.zeros((len(pairs), len(tset)), np.float32); tj = {t: j for j, t in enumerate(tset)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Xtr, Xte = feats(tr_all), feats(te_all)
        Yte_rare = ymat(te_all, rare_t); cols = np.where(Yte_rare.sum(0) > 0)[0]

        def ap_of(tset, aux_w=None):
            net = train(Xtr, ymat(tr_all, tset), dev, aux_w=aux_w)
            with torch.no_grad():
                sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            ridx = [tset.index(t) for t in rare_t]; sc = sc[:, ridx]
            return float(np.mean([average_precision_score(Yte_rare[:, c], sc[:, c]) for c in cols]))
        ap_ro = ap_of(rare_t); res["rare_only"].append(ap_ro)
        line = f"  seed {seed}: rare_only={ap_ro:.4f}"
        for name, tk, w in CONFIGS:
            rel = rel_cache[tk]; aug = rel + rare_t
            aw = np.array([w if t in rel else 1.0 for t in aug], np.float32)
            ap = ap_of(aug, aux_w=aw); res[name].append(ap); res["d_" + name].append(ap - ap_ro)
            line += f" {name}={ap:.4f}"
        print(line, flush=True); (OUT / "aux_robustness_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "test": "robustness of cooccur_aux selective transfer, 10 seeds"},
           "DELTA_vs_rare_only": {name: ci(res["d_" + name]) for name, _, _ in CONFIGS}}
    (OUT / "aux_robustness.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
