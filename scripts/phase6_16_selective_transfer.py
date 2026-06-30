#!/usr/bin/env python
"""Phase 6.16 — SELECTIVE related-transfer on clean DrugBank (fixes why naive transfer failed).

Naive joint (6.14) HURT rare prediction because ALL common types dominate/distract the shared encoder.
Selective transfer fixes the failure mode: for each rare type, transfer ONLY from the common types it
mechanistically CO-OCCURS with (a pair carrying rare type r often also carries related common types).
Internally controlled on DrugBank (same outcome/eval; only the training-type-set varies):
  rare_only        : rare types only                              (no transfer baseline)
  naive_all        : rare + ALL common                            (known to hurt)
  selective_related: rare + the common types co-occurring with rare (union of per-rare top-3)
  cooccur_aux      : rare heads + related-common as AUXILIARY (soft, down-weighted) transfer
DELTA vs rare_only over 5 seeds, bootstrap CI. excludes_0 positive => selective transfer helps.
Out -> artifacts/research/phase6/selective_transfer.json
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
TOPK = 3


def train(X, Y, dev, aux_w=None, epochs=40, lr=1e-3, bs=4096):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 200)
    if aux_w is not None:
        pw = pw * torch.tensor(aux_w, device=dev)
    net = MLP(X.shape[1], Y.shape[1]).to(dev)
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
    # co-occurrence: for each rare type, its top-k co-occurring COMMON types
    type_pairs = defaultdict(set)
    for fs, ts in pair_types.items():
        for t in ts:
            type_pairs[t].add(fs)
    related = set()
    for r in rare_t:
        sims = sorted(common_t, key=lambda c: len(type_pairs[r] & type_pairs[c]) / max(1, len(type_pairs[r])), reverse=True)
        related.update(sims[:TOPK])
    related = sorted(related)
    print(f"drugs={len(drugs)} common={len(common_t)} rare={len(rare_t)} related_common(selected)={len(related)}", flush=True)

    res = {k: [] for k in ["rare_only", "naive_all", "selective_related", "cooccur_aux",
                           "d_naive", "d_selective", "d_aux"]}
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
        Yte_rare = ymat(te_all, rare_t); rankable = Yte_rare.sum(0) > 0
        cols = np.where(rankable)[0]

        def rare_ap_cols(sc):
            return float(np.mean([average_precision_score(Yte_rare[:, c], sc[:, c]) for c in cols]))

        def fit_eval(tset, aux_w=None):
            net = train(Xtr, ymat(tr_all, tset), dev, aux_w=aux_w)
            with torch.no_grad():
                sc = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            ridx = [tset.index(t) for t in rare_t]
            return rare_ap_cols(sc[:, ridx])
        ap_ro = fit_eval(rare_t)
        ap_naive = fit_eval(common_t + rare_t)
        ap_sel = fit_eval(related + rare_t)
        # cooccur_aux: related-common as auxiliary, down-weighted 0.3; rare weight 1
        aug = related + rare_t; aw = np.ones(len(aug), np.float32)
        for j, t in enumerate(aug):
            aw[j] = 0.3 if t in related else 1.0
        ap_aux = fit_eval(aug, aux_w=aw)

        res["rare_only"].append(ap_ro); res["naive_all"].append(ap_naive)
        res["selective_related"].append(ap_sel); res["cooccur_aux"].append(ap_aux)
        res["d_naive"].append(ap_naive - ap_ro); res["d_selective"].append(ap_sel - ap_ro); res["d_aux"].append(ap_aux - ap_ro)
        print(f"  seed {seed}: rare_only={ap_ro:.4f} naive={ap_naive:.4f} selective={ap_sel:.4f} aux={ap_aux:.4f}", flush=True)
        (OUT / "selective_transfer_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)],
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-06-30", "outcome": "DrugBank clean; SELECTIVE related-transfer", "topk": TOPK},
           "rare_AP": {k: ci(res[k]) for k in ["rare_only", "naive_all", "selective_related", "cooccur_aux"]},
           "DELTA_vs_rare_only": {"naive_all": ci(res["d_naive"]), "selective_related": ci(res["d_selective"]),
                                  "cooccur_aux": ci(res["d_aux"])}}
    (OUT / "selective_transfer.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
