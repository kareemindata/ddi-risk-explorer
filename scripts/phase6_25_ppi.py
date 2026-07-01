#!/usr/bin/env python
"""Phase 6.25 — PPI network proximity: do drugs whose TARGETS interact (STRING) predict rare DDIs?

Deepest mechanism layer: two drugs may interact if their protein targets are functionally connected in
the protein-protein interaction network (STRING, high-confidence >=700). Pair feature = cross-edges
between drugA's targets and drugB's targets, shared targets, edge density. On clean DrugBank rare-type
prediction, drug-disjoint cold, 10 seeds, drugs with networked targets (916):
  structure          : Morgan fingerprint pair
  structure+ppi      : + PPI-proximity scalars
  structure+shuffled : + PPI scalars with target sets shuffled across drugs (specificity control)
DELTA (ppi - structure) and (ppi - shuffled). Out -> .../ppi.json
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
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
RARE_MAX, NEG_RATIO = 128, 2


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
    adj = {g: set(v) for g, v in json.load(open(ROOT / "data/external/string/gene_adj.json")).items()}
    dbt = {d: set(v) for d, v in json.load(open(ROOT / "data/external/string/drugbank_drug_targets.json")).items()}
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    drugs = [d for d in sorted(dbt) if d in sm and Chem.MolFromSmiles(sm[d]) is not None]
    didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sm[d]), 2, nBits=1024), np.float32) for d in drugs])
    TG = [dbt[d] for d in drugs]
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)}", flush=True)

    EMPTY = frozenset()

    def ppi_feat(a, b, TGv):
        out = np.zeros((len(a), 5), np.float32)
        for k, (i, j) in enumerate(zip(a, b)):
            Ta, Tb = TGv[i], TGv[j]
            cross = sum(len(adj.get(g, EMPTY) & Tb) for g in Ta)
            shared = len(Ta & Tb); den = cross / max(1, len(Ta) * len(Tb))
            out[k] = [np.log1p(cross), shared, den, np.log1p(len(Ta)), np.log1p(len(Tb))]
        return out

    def sp(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    res = {k: [] for k in ["structure", "ppi", "shuffled", "d_ppi", "d_vs_shuf"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); sh = rng.permutation(len(drugs)); TGsh = [TG[k] for k in sh]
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
        P_tr = np.concatenate([S_tr, ppi_feat(atr, btr, TG)], 1); P_te = np.concatenate([S_te, ppi_feat(ate, bte, TG)], 1)
        H_tr = np.concatenate([S_tr, ppi_feat(atr, btr, TGsh)], 1); H_te = np.concatenate([S_te, ppi_feat(ate, bte, TGsh)], 1)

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
        a_s, a_p, a_h = ap(S_tr, S_te), ap(P_tr, P_te), ap(H_tr, H_te)
        res["structure"].append(a_s); res["ppi"].append(a_p); res["shuffled"].append(a_h)
        res["d_ppi"].append(a_p - a_s); res["d_vs_shuf"].append(a_p - a_h)
        print(f"  seed {seed}: structure={a_s:.4f} +ppi={a_p:.4f} +shuffled={a_h:.4f} | ppi-struct={a_p-a_s:+.4f} ppi-shuf={a_p-a_h:+.4f}", flush=True)
        (OUT / "ppi_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "STRING PPI network proximity, rare DrugBank, 10 seeds"},
           "rare_AP": {k: ci(res[k]) for k in ["structure", "ppi", "shuffled"]},
           "DELTA_ppi_over_structure": ci(res["d_ppi"]),
           "DELTA_ppi_vs_shuffled (specificity)": ci(res["d_vs_shuf"])}
    (OUT / "ppi.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
