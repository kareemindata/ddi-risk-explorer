#!/usr/bin/env python
"""Phase 6.22 — richer structure encoder: does a chemical FOUNDATION MODEL beat crude fingerprints?

Insight from 6.21: structure is a sufficient statistic for DDI, so the lever is reading structure BETTER,
not adding more data. ChemBERTa (RoBERTa pretrained on ~77M molecules) reads SMILES far deeper than an
ECFP bit-vector. On clean DrugBank rare-type prediction, drug-disjoint cold, 10 seeds:
  ecfp      : Morgan fingerprint pair               (crude structure)
  chemberta : ChemBERTa mean-pooled embedding pair  (foundation-model structure)
DELTA (chemberta - ecfp) on rare AP, bootstrap CI. excludes_0 positive => a smarter read of the same
chemistry improves rare-DDI detection (a real, useful positive). Out -> .../chemberta.json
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
from transformers import AutoTokenizer, AutoModel

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
RARE_MAX, NEG_RATIO = 150, 2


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
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    drugs = [d for d in sorted(sm) if Chem.MolFromSmiles(sm[d]) is not None]
    didx = {d: i for i, d in enumerate(drugs)}
    # ECFP
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sm[d]), 2, nBits=1024), np.float32) for d in drugs])
    # ChemBERTa embeddings (mean-pooled)
    print("embedding SMILES with ChemBERTa...", flush=True)
    tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    mdl = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM").to(dev).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(drugs), 128):
            batch = [sm[d] for d in drugs[i:i + 128]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            out = mdl(**enc).last_hidden_state                 # (B, L, 384)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(pooled.cpu().numpy())
    CBm = np.concatenate(embs).astype(np.float32)
    CBm = (CBm - CBm.mean(0)) / (CBm.std(0) + 1e-6)
    del mdl; torch.cuda.empty_cache()

    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)} chemberta_dim={CBm.shape[1]}", flush=True)

    def pf(M, a, b):
        return np.concatenate([M[a], M[b], M[a] * M[b]], 1).astype(np.float32)

    res = {"ecfp": [], "chemberta": [], "delta": []}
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

        def ymat(pairs):
            Y = np.zeros((len(pairs), len(rare_t)), np.float32); tj = {t: j for j, t in enumerate(rare_t)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Ytr, Yte = ymat(tr_all), ymat(te_all); cols = np.where(Yte.sum(0) > 0)[0]

        def ap(M):
            net = train(pf(M, atr, btr), Ytr, dev)
            with torch.no_grad():
                sc = net(torch.tensor(pf(M, ate, bte), device=dev)).cpu().numpy()
            return float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))
        a_e, a_c = ap(FPm), ap(CBm)
        res["ecfp"].append(a_e); res["chemberta"].append(a_c); res["delta"].append(a_c - a_e)
        print(f"  seed {seed}: ecfp={a_e:.4f} chemberta={a_c:.4f} (delta={a_c-a_e:+.4f})", flush=True)
        (OUT / "chemberta_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "ChemBERTa vs ECFP, rare DrugBank, 10 seeds"},
           "rare_AP": {"ecfp": ci(res["ecfp"]), "chemberta": ci(res["chemberta"])},
           "DELTA_chemberta_minus_ecfp": ci(res["delta"])}
    (OUT / "chemberta.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
