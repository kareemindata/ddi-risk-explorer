#!/usr/bin/env python
"""Phase 6.24 — molecular GNN on atoms+bonds, trained END-TO-END for rare DDI (vs fingerprint).

A real graph neural network over each molecule's atoms and bonds, learned directly on the DDI task --
not a precomputed fingerprint. Clean DrugBank rare-type prediction, drug-disjoint cold, 10 seeds.
  fingerprint : Morgan bit-vector + MLP        (baseline)
  molgnn      : GIN over atom/bond graph, end-to-end
DELTA (molgnn - fingerprint) rare AP, bootstrap CI. Out -> .../molgnn.json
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
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.data import Data, Batch

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024, 99, 314]
RARE_MAX, NEG_RATIO, H = 128, 2, 128
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]


def mol_graph(smiles):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = []
    for a in m.GetAtoms():
        x.append([a.GetAtomicNum() / 100, a.GetDegree() / 5, a.GetFormalCharge(), a.GetTotalNumHs() / 5,
                  int(a.GetIsAromatic()), int(a.IsInRing())] + [int(a.GetHybridization() == h) for h in HYB])
    ei = [[], []]
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ei[0] += [i, j]; ei[1] += [j, i]
    if not ei[0]:
        ei = [[0], [0]]
    return Data(x=torch.tensor(x, dtype=torch.float32), edge_index=torch.tensor(ei, dtype=torch.long))


class GNN(nn.Module):
    def __init__(self, fin, nout, h=H):
        super().__init__()
        self.lin = nn.Linear(fin, h)
        self.convs = nn.ModuleList([GINConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, nout))

    def embed(self, batch):
        x = torch.relu(self.lin(batch.x))
        for c in self.convs:
            x = torch.relu(c(x, batch.edge_index))
        return global_mean_pool(x, batch.batch)             # (n_graphs, h)

    def forward(self, batch, ia, ib):
        e = self.embed(batch); ea, eb = e[ia], e[ib]
        return self.head(torch.cat([ea, eb, ea * eb], 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    graphs = {}
    for d, smi in sm.items():
        g = mol_graph(smi)
        if g is not None:
            graphs[d] = g
    drugs = sorted(graphs); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sm[d]), 2, nBits=1024), np.float32) for d in drugs])
    big = Batch.from_data_list([graphs[d] for d in drugs]).to(dev)   # all drug graphs, encoded each step
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts(); rare_t = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} rare_types={len(rare_t)} atom_feat={big.x.shape[1]}", flush=True)

    res = {"fingerprint": [], "molgnn": [], "delta": []}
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
        atr = np.array([didx[p[0]] for p in tr_all]); btr = np.array([didx[p[1]] for p in tr_all])
        ate = np.array([didx[p[0]] for p in te_all]); bte = np.array([didx[p[1]] for p in te_all])

        def ymat(pairs):
            Y = np.zeros((len(pairs), len(rare_t)), np.float32); tj = {t: j for j, t in enumerate(rare_t)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y
        Ytr, Yte = ymat(tr_all), ymat(te_all); cols = np.where(Yte.sum(0) > 0)[0]
        posw = np.clip((Ytr.shape[0] - Ytr.sum(0)) / np.clip(Ytr.sum(0), 1, None), 1, 200).astype(np.float32)

        # fingerprint baseline
        def fp_pair(a, b):
            return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)
        fpnet = nn.Sequential(nn.Linear(3072, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, len(rare_t))).to(dev)
        opt = torch.optim.Adam(fpnet.parameters(), 1e-3, weight_decay=1e-5)
        lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posw, device=dev))
        Xtr = torch.tensor(fp_pair(atr, btr), device=dev); Yt = torch.tensor(Ytr, device=dev)
        idx = np.arange(len(tr_all))
        for _ in range(40):
            rng.shuffle(idx)
            for s in range(0, len(idx), 4096):
                bi = idx[s:s + 4096]; opt.zero_grad(); loss = lf(fpnet(Xtr[bi]), Yt[bi]); loss.backward(); opt.step()
        fpnet.eval()
        with torch.no_grad():
            sc = fpnet(torch.tensor(fp_pair(ate, bte), device=dev)).cpu().numpy()
        ap_fp = float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))

        # molecular GNN, end-to-end
        gnet = GNN(big.x.shape[1], len(rare_t)).to(dev)
        opt = torch.optim.Adam(gnet.parameters(), 1e-3, weight_decay=1e-5)
        atr_t = torch.tensor(atr, device=dev); btr_t = torch.tensor(btr, device=dev)
        gnet.train()
        for _ in range(40):
            perm2 = torch.randperm(len(tr_all), device=dev)
            for s in range(0, len(tr_all), 4096):
                bi = perm2[s:s + 4096]
                opt.zero_grad(); out = gnet(big, atr_t[bi], btr_t[bi]); loss = lf(out, Yt[bi]); loss.backward(); opt.step()
        gnet.eval()
        with torch.no_grad():
            sc = gnet(big, torch.tensor(ate, device=dev), torch.tensor(bte, device=dev)).cpu().numpy()
        ap_g = float(np.mean([average_precision_score(Yte[:, c], sc[:, c]) for c in cols]))
        res["fingerprint"].append(ap_fp); res["molgnn"].append(ap_g); res["delta"].append(ap_g - ap_fp)
        print(f"  seed {seed}: fingerprint={ap_fp:.4f} molgnn={ap_g:.4f} (delta={ap_g-ap_fp:+.4f})", flush=True)
        (OUT / "molgnn_partial.json").write_text(json.dumps(res, indent=1))

    def ci(v):
        v = np.array(v); rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "molecular GIN end-to-end vs fingerprint, rare DrugBank, 10 seeds"},
           "rare_AP": {"fingerprint": ci(res["fingerprint"]), "molgnn": ci(res["molgnn"])},
           "DELTA_molgnn_minus_fingerprint": ci(res["delta"])}
    (OUT / "molgnn.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
