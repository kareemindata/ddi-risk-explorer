#!/usr/bin/env python
"""Phase 6.29 — ALL datasets as ONE joint training signal (Kareem's actual claim).

Not one outcome at a time. A single model that predicts TWOSIDES serious-rare side effects while ALSO
learning, as AUXILIARY heads on the SAME shared encoder: DrugBank interaction types + biology
(pathways/PPI). If the extra datasets carry transferable knowledge, the auxiliary supervision reshapes
the shared encoder and improves TWOSIDES serious-rare detection on unseen drug pairs.

Strict drug-disjoint cold, 12 gate splits. Shared MLP encoder on structure(graph-emb) pair; heads:
  main : TWOSIDES labels (serious-rare evaluated)
  aux  : DrugBank type labels (for pairs present in DrugBank; masked otherwise)
Compare main-only vs main+aux (DrugBank) vs main+aux+bio. Paired DELTA over splits, bootstrap CI.
Out -> .../all_datasets.json
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
from sklearn.metrics import average_precision_score

SC = ROOT / "artifacts" / "research" / "strict_cold_split"
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "phase6"
TOPK_PATH = 150


class JointNet(nn.Module):
    """shared encoder on pair features -> main head (TWOSIDES) + optional aux heads (DrugBank types)."""
    def __init__(self, fin, n_main, n_aux, h=256, use_aux=True):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU())
        self.main = nn.Linear(h, n_main)
        self.aux = nn.Linear(h, n_aux) if use_aux and n_aux > 0 else None

    def forward(self, x):
        z = self.enc(x)
        return self.main(z), (self.aux(z) if self.aux is not None else None)


def pair_feat(D, i1, i2):
    a, b = D[i1], D[i2]
    return np.concatenate([a, b, np.abs(a - b), a * b], 1).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); row_of = ctx.row_of; rng = np.random.default_rng(0); N = ctx.n_drugs
    # structure
    gz = np.load(RQ5 / "rq5_drug_graph_emb.npz", allow_pickle=True)
    gids = {d: i for i, d in enumerate(gz["ids"].astype(str))} if "ids" in gz.files else None
    emb = gz[[k for k in gz.files if k != "ids"][0]]
    STRUCT = np.zeros((N, emb.shape[1]), np.float32)
    for d, j in (gids.items() if gids else []):
        r = row_of.get(d)
        if r is not None and 0 <= r < N:
            STRUCT[r] = emb[j]
    STRUCT = (STRUCT - STRUCT.mean(0)) / (STRUCT.std(0) + 1e-6)
    # biology (pathway profile) appended to per-drug structure for the +bio arm
    rx2p = {k: set(v) for k, v in json.load(open(ROOT / "data/external/reactome/our_drug_pathways.json")).items()}
    freq = Counter(p for s in rx2p.values() for p in s); top = [p for p, _ in freq.most_common(TOPK_PATH)]; tj = {p: j for j, p in enumerate(top)}
    PROF = np.zeros((N, TOPK_PATH), np.float32)
    for rx, ps in rx2p.items():
        r = row_of.get(rx)
        if r is not None and r < N:
            for p in ps:
                if p in tj:
                    PROF[r, tj[p]] = 1.0
    STRUCT_BIO = np.concatenate([STRUCT, PROF], 1)
    # DrugBank aux labels per TWOSIDES pair
    pair_db = {int(k): v for k, v in json.load(open(RQ5 / "twosides_pair_drugbank_types.json")).items()}
    db_types = sorted({t for v in pair_db.values() for t in v}); dbj = {t: i for i, t in enumerate(db_types)}
    n_aux = len(db_types)

    cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv"); gate = cand[cand.GATE_pass == True]  # noqa: E712
    d1 = ctx.pairs.ID1.map(row_of).fillna(0).astype(int).to_numpy(); d2 = ctx.pairs.ID2.map(row_of).fillna(0).astype(int).to_numpy()

    def aux_targets(pair_idx):
        A = np.zeros((len(pair_idx), n_aux), np.float32); M = np.zeros(len(pair_idx), np.float32)
        for r, pi in enumerate(pair_idx):
            ts = pair_db.get(int(pi))
            if ts:
                M[r] = 1.0
                for t in ts:
                    A[r, dbj[t]] = 1.0
        return A, M

    def train_joint(Xtr, Ytr, Atr, Mtr, dev, use_aux, lam=1.0, epochs=25, bs=8192):
        Xt = torch.tensor(Xtr, device=dev); Yt = torch.tensor(Ytr.toarray(), dtype=torch.float32, device=dev)
        At = torch.tensor(Atr, device=dev); Mt = torch.tensor(Mtr, device=dev)
        pos = Yt.sum(0); pw = torch.clamp((Yt.shape[0] - pos) / pos.clamp(min=1), 1, 500)
        net = JointNet(Xtr.shape[1], Ytr.shape[1], n_aux, use_aux=use_aux).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
        mainloss = nn.BCEWithLogitsLoss(pos_weight=pw)
        auxloss = nn.BCEWithLogitsLoss(reduction="none")
        n = Xtr.shape[0]; idx = np.arange(n); r2 = np.random.default_rng(0); net.train()
        for _ in range(epochs):
            r2.shuffle(idx)
            for s in range(0, n, bs):
                bi = idx[s:s + bs]
                mo, ao = net(Xt[bi]); loss = mainloss(mo, Yt[bi])
                if use_aux and ao is not None:
                    m = Mt[bi]
                    if m.sum() > 0:
                        al = auxloss(ao, At[bi]).mean(1) * m
                        loss = loss + lam * al.sum() / m.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); return net

    def evaluate(D, use_aux, arms_key):
        for r in gate.itertuples():
            try:
                spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
                part = ctx.partition(spec); tr, va, te = ctx.pair_rows(part)
                if len(te) < 200:
                    continue
                tf = np.asarray(ctx.Y[tr].sum(0)).ravel(); cols = np.where(tf >= 1)[0]
                band = T.band_vec(tf[cols]); serious = ctx.sev_serious[cols]
                srmask = np.isin(band, ["rare", "extreme"]) & serious
                Ytr = ctx.Y[tr][:, cols]
                te_eval = te if len(te) <= 12000 else rng.choice(te, 12000, replace=False)
                Yd = ctx.Y[te_eval][:, cols].toarray().astype(np.int8); rankable = Yd.sum(0) > 0
                Xtr = pair_feat(D, d1[tr], d2[tr]); Xte = pair_feat(D, d1[te_eval], d2[te_eval])
                Atr, Mtr = aux_targets(tr)
                net = train_joint(Xtr, Ytr, Atr, Mtr, dev, use_aux)
                with torch.no_grad():
                    mo, _ = net(torch.tensor(Xte, device=dev)); sc = mo.cpu().numpy()
                sccols = np.where(srmask & rankable)[0]
                if len(sccols) == 0:
                    continue
                ap = float(np.mean([average_precision_score(Yd[:, c], sc[:, c]) for c in sccols]))
                RES[arms_key].append((f"{r.ratio}|{r.mode}|s{r.seed}", ap))
                print(f"  [{arms_key}] {r.ratio}|{r.mode}|s{r.seed}: SR-AP={ap:.5f}", flush=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"  FAILED [{arms_key}] {r.ratio}|{r.mode}|s{r.seed}: {type(e).__name__}: {e}", flush=True)

    RES = {"main_only": [], "main_aux_db": [], "main_aux_db_bio": []}
    evaluate(STRUCT, False, "main_only")
    evaluate(STRUCT, True, "main_aux_db")
    evaluate(STRUCT_BIO, True, "main_aux_db_bio")

    def paired(a_key, b_key):
        da = dict(RES[a_key]); db_ = dict(RES[b_key]); keys = sorted(set(da) & set(db_))
        d = np.array([da[k] - db_[k] for k in keys])
        if len(d) < 2:
            return None
        bs = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(d.mean()), 6), "ci": [round(lo, 6), round(hi, 6)], "n": len(d),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}

    def mean_ap(k):
        v = np.array([a for _, a in RES[k]])
        return {"mean": round(float(v.mean()), 6), "n": len(v)} if len(v) else None
    out = {"_provenance": {"date": "2026-07-01", "test": "ALL datasets joint (TWOSIDES main + DrugBank/bio aux), serious-rare, 12 splits", "n_aux_db_types": n_aux},
           "serious_rare_AP": {k: mean_ap(k) for k in RES},
           "DELTA_aux_db_over_main": paired("main_aux_db", "main_only"),
           "DELTA_aux_db_bio_over_main": paired("main_aux_db_bio", "main_only")}
    (OUT / "all_datasets.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
