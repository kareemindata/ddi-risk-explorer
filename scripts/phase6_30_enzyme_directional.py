#!/usr/bin/env python
"""Phase 6.30 — the pharmacist's mechanism: DIRECTIONAL enzyme interaction (inhibitor -> substrate).

Our earlier biology features were SYMMETRIC ("do A and B share a target?") -- and they were redundant.
The pharmacist corrected us: a DDI is usually not two drugs bonding; it's drug A inhibiting/inducing an
enzyme that drug B DEPENDS ON. That relationship is DIRECTIONAL: [A inhibits CYP E] x [B is substrate of
E]. We never modeled this. Data: TDC CYP inhibition (5 CYPs) + substrate (2C9/2D6/3A4), by InChIKey.

Clean DrugBank, drug-disjoint cold, 10 seeds, drugs with enzyme data. Directional pair feature added to
structure. Evaluated on the interaction types the mechanism actually explains (METABOLIC / serum-conc)
and on rare types.
  structure          : Morgan fingerprint pair
  structure+enzyme   : + directional inhibitor->substrate + shared-inhibition features
  structure+shuffled : enzyme profiles shuffled across drugs (specificity control)
Out -> .../enzyme_directional.json
"""
from __future__ import annotations
import json
import re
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
NEG_RATIO, RARE_MAX = 2, 128
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
SUBCYPS = ["CYP2C9", "CYP2D6", "CYP3A4"]
METAB = re.compile(r"metabolism|serum concentration", re.I)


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
    inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    # keep drugs with inhibitor data + valid structure
    drugs, IK = [], {}
    for d, smi in sm.items():
        k = ikey(smi)
        if k and Chem.MolFromSmiles(smi) is not None and any(k in inhib[c] for c in CYPS):
            drugs.append(d); IK[d] = k
    drugs = sorted(drugs); didx = {d: i for i, d in enumerate(drugs)}
    FPm = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sm[d]), 2, nBits=1024), np.float32) for d in drugs])
    INH = np.array([[inhib[c].get(IK[d], 0) for c in CYPS] for d in drugs], np.float32)      # n x 5
    SUB = np.array([[subs[c].get(IK[d], 0) for c in SUBCYPS] for d in drugs], np.float32)      # n x 3
    subidx = [CYPS.index(c) for c in SUBCYPS]
    db = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    types = sorted(db.Y.unique()); tfreq = db.Y.value_counts()
    tmap = {int(y): m for y, m in zip(db.Y, db.Map)}
    metab_types = [t for t in types if METAB.search(str(tmap.get(t, "")))]
    rare_types = [t for t in types if tfreq[t] < RARE_MAX]
    pair_types = defaultdict(set)
    for a, b, t in zip(db.ID1, db.ID2, db.Y):
        pair_types[frozenset((a, b))].add(t)
    pos_pairs = [tuple(p) for p in pair_types]
    print(f"drugs={len(drugs)} metab_types={len(metab_types)} rare_types={len(rare_types)}", flush=True)

    def enz_pair(a, b, INHv, SUBv):
        # directional: A inhibits E * B substrate of E  (and reverse)
        ab = INHv[a][:, subidx] * SUBv[b]          # (n,3) A inhibits, B substrate
        ba = INHv[b][:, subidx] * SUBv[a]          # B inhibits, A substrate
        both_inh = INHv[a] * INHv[b]               # (n,5) both inhibit same CYP
        tot = np.concatenate([ab.sum(1, keepdims=True), ba.sum(1, keepdims=True),
                              np.maximum(ab, ba).sum(1, keepdims=True)], 1)
        return np.concatenate([ab, ba, both_inh, tot], 1).astype(np.float32)

    def sp(a, b):
        return np.concatenate([FPm[a], FPm[b], FPm[a] * FPm[b]], 1).astype(np.float32)

    RES = {k: {"structure": [], "enzyme": [], "shuffled": [], "d_enz": [], "d_shuf": []} for k in ["metabolic", "rare"]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); shf = rng.permutation(len(drugs)); INHs, SUBs = INH[shf], SUB[shf]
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
        E_tr = np.concatenate([S_tr, enz_pair(atr, btr, INH, SUB)], 1); E_te = np.concatenate([S_te, enz_pair(ate, bte, INH, SUB)], 1)
        H_tr = np.concatenate([S_tr, enz_pair(atr, btr, INHs, SUBs)], 1); H_te = np.concatenate([S_te, enz_pair(ate, bte, INHs, SUBs)], 1)

        def ymat(pairs, tset):
            Y = np.zeros((len(pairs), len(tset)), np.float32); tj = {t: j for j, t in enumerate(tset)}
            for i, p in enumerate(pairs):
                for t in pair_types.get(frozenset(p), ()):
                    if t in tj:
                        Y[i, tj[t]] = 1
            return Y

        def ap(Xtr, Xte, Ytr, Yte, cols):
            net = train(Xtr, Ytr, dev)
            with torch.no_grad():
                scv = net(torch.tensor(Xte, device=dev)).cpu().numpy()
            return float(np.mean([average_precision_score(Yte[:, c], scv[:, c]) for c in cols]))
        for key, tset in [("metabolic", metab_types), ("rare", rare_types)]:
            Ytr, Yte = ymat(tr_all, tset), ymat(te_all, tset); cols = np.where(Yte.sum(0) > 0)[0]
            if len(cols) == 0:
                continue
            a_s = ap(S_tr, S_te, Ytr, Yte, cols); a_e = ap(E_tr, E_te, Ytr, Yte, cols); a_h = ap(H_tr, H_te, Ytr, Yte, cols)
            R = RES[key]; R["structure"].append(a_s); R["enzyme"].append(a_e); R["shuffled"].append(a_h)
            R["d_enz"].append(a_e - a_s); R["d_shuf"].append(a_e - a_h)
        print(f"  seed {seed}: metab[str={RES['metabolic']['structure'][-1]:.4f} enz={RES['metabolic']['enzyme'][-1]:.4f}] "
              f"rare[str={RES['rare']['structure'][-1]:.4f} enz={RES['rare']['enzyme'][-1]:.4f}]", flush=True)
        (OUT / "enzyme_directional_partial.json").write_text(json.dumps(RES, indent=1))

    def ci(v):
        v = np.array(v)
        if len(v) < 2:
            return None
        rng = np.random.default_rng(0); bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 5), "ci": [round(lo, 5), round(hi, 5)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-03", "test": "directional enzyme (inhibitor->substrate) vs structure, DrugBank, 10 seeds"}}
    for key in ["metabolic", "rare"]:
        R = RES[key]
        out[key] = {"AP": {k: ci(R[k]) for k in ["structure", "enzyme", "shuffled"]},
                    "DELTA_enzyme_over_structure": ci(R["d_enz"]), "DELTA_enzyme_vs_shuffled": ci(R["d_shuf"])}
    (OUT / "enzyme_directional.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
