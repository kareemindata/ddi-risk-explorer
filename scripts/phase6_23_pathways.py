#!/usr/bin/env python
"""Phase 6.23 — DEEP mechanism: do shared BIOLOGICAL PATHWAYS (Reactome) predict rare DDIs beyond chemistry?

Kareem's richer hypothesis: two drugs interact not only if they hit the SAME protein, but if their
targets sit in the SAME biological pathway. Built drug -> targets (full DGIdb) -> pathways (Reactome,
2496 pathways, ~23/drug). On clean DrugBank rare-type prediction, drug-disjoint cold, 10 seeds, drugs
restricted to those with pathway profiles (916):
  structure          : Morgan fingerprint pair
  structure+pathway  : + pathway profile (top-K) + pair pathway OVERLAP (shared count, Jaccard)
  structure+shuffled : + pathway views shuffled across drugs (specificity control)
DELTA (path - structure) and (path - shuffled). excludes_0 positive + path>shuffled => pathway mechanism
adds real rare-DDI signal beyond chemistry. Out -> .../pathways.json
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
from rdkit.Chem import AllChem
from sklearn.metrics import average_precision_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
RARE_MAX, NEG_RATIO, TOPK = 150, 2, 256


class MLP(nn.Module):
    def __init__(self, fin, nout, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU())
        self.head = nn.Linear(h, nout)

    def forward(self, x):
        return self.head(self.net(x))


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
    dp = json.load(open(ROOT / "data/external/reactome/drugbank_drug_pathways.json"))
    dp = {d: set(v) for d, v in dp.items()}
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    drugs = [d for d in sorted(dp) if d in sm and Chem.MolFromSmiles(sm[d]) is not None]  # only drugs with pathways
    didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sm[d]), 2, nBits=1024), np.float32) for d in drugs])
    # top-K pathways among these drugs -> binary profile
    freq = Counter(p for d in drugs for p in dp[d]); top = [p for p, _ in freq.most_common(TOPK)]
    tj = {p: j for j, p in enumerate(top)}
    PROF = np.zeros((len(drugs), TOPK), np.float32)
    for i, d in enumerate(drugs):
        for p in dp[d]:
            if p in tj:
                PROF[i, tj[p]] = 1.0
    PSET = [dp[d] for d in drugs]                                    # full pathway sets (for overlap)
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs(with pathways)={len(drugs)} rare_types={len(rare_t)} topK={TOPK}", flush=True)

    def struct_pair(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    def path_pair(a, b, prof, psets):
        prod = prof[a] * prof[b]
        ov = np.array([[len(psets[i] & psets[j]), len(psets[i] | psets[j]),
                        len(psets[i] & psets[j]) / max(1, len(psets[i] | psets[j]))]
                       for i, j in zip(a, b)], np.float32)
        return np.concatenate([prof[a], prof[b], prod, ov], 1).astype(np.float32)

    res = {k: [] for k in ["structure", "path", "shuffled", "d_path", "d_vs_shuf"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); sh = rng.permutation(len(drugs))
        PROFsh = PROF[sh]; PSETsh = [PSET[k] for k in sh]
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
        S_tr, S_te = struct_pair(atr, btr), struct_pair(ate, bte)
        P_tr = np.concatenate([S_tr, path_pair(atr, btr, PROF, PSET)], 1)
        P_te = np.concatenate([S_te, path_pair(ate, bte, PROF, PSET)], 1)
        H_tr = np.concatenate([S_tr, path_pair(atr, btr, PROFsh, PSETsh)], 1)
        H_te = np.concatenate([S_te, path_pair(ate, bte, PROFsh, PSETsh)], 1)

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
        a_s, a_p, a_h = ap(S_tr, S_te), ap(P_tr, P_te), ap(H_tr, H_te)
        res["structure"].append(a_s); res["path"].append(a_p); res["shuffled"].append(a_h)
        res["d_path"].append(a_p - a_s); res["d_vs_shuf"].append(a_p - a_h)
        print(f"  seed {seed}: structure={a_s:.4f} +pathway={a_p:.4f} +shuffled={a_h:.4f} | path-struct={a_p-a_s:+.4f} path-shuf={a_p-a_h:+.4f}", flush=True)
        (OUT / "pathways_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "Reactome pathway mechanism, rare DrugBank, 10 seeds"},
           "rare_AP": {k: ci(res[k]) for k in ["structure", "path", "shuffled"]},
           "DELTA_pathway_over_structure": ci(res["d_path"]),
           "DELTA_pathway_vs_shuffled (specificity)": ci(res["d_vs_shuf"])}
    (OUT / "pathways.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
