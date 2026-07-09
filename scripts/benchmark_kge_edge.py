#!/usr/bin/env python
"""Standard polypharmacy benchmark protocol (Decagon / SimplE): EDGE-level transductive
link prediction. Hold out 10% of the (drug, side-effect, drug) positive edges per side
effect; the pair keeps its other side effects in training. Predict held-out edges vs
sampled non-edges, per side effect. Report mean AND median AUROC/AP (the SOTA paper
reports median 0.978).

Models: SimplE / DistMult / ComplEx (id-embedding tensor factorization) — pure
collaborative, the correct family for this transductive edge task.

  python scripts/benchmark_kge_edge.py --model simple --dim 256
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as R                                    # noqa: E402
from src.ddi_risk_explorer.research import losses as L               # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig     # noqa: E402
OUT = ROOT / "artifacts" / "research" / "reports"


class KGE(nn.Module):
    def __init__(self, n_drugs, n_labels, dim=256, model="simple"):
        super().__init__()
        self.model = model
        self.h = nn.Embedding(n_drugs, dim); self.t = nn.Embedding(n_drugs, dim)
        self.r = nn.Embedding(n_labels, dim); self.ri = nn.Embedding(n_labels, dim)
        for e in (self.h, self.t, self.r, self.ri):
            nn.init.normal_(e.weight, std=0.05)

    def forward(self, a, b):
        ha, ta, hb, tb = self.h(a), self.t(a), self.h(b), self.t(b)
        if self.model == "distmult":
            return (ha * hb) @ self.r.weight.t()
        # SimplE: 0.5(<h_a, r, t_b> + <h_b, r_inv, t_a>)  — asymmetric CP
        return 0.5 * ((ha * tb) @ self.r.weight.t() + (hb * ta) @ self.ri.weight.t())

    def score_triple(self, a, l, b):
        """Score a specific (drug_a, side_effect_l, drug_b) triple — for negative sampling."""
        ha, ta, hb, tb = self.h(a), self.t(a), self.h(b), self.t(b)
        rl, ril = self.r(l), self.ri(l)
        if self.model == "distmult":
            return (ha * rl * hb).sum(-1)
        return 0.5 * ((ha * rl * tb).sum(-1) + (hb * ril * ta).sum(-1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="simple", choices=["simple", "distmult"])
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--labelset", default="top964", choices=["top964", "freq500"])
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    dev = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42); rng = np.random.default_rng(42)
    data = R.load_everything(dev)
    Y, d1, d2 = data["Y"], data["d1"], data["d2"]
    tf = data["band_index"].sort_values("col")["train_freq"].astype(int).to_numpy()
    cols = np.sort(np.argsort(-tf)[:964]) if args.labelset == "top964" else np.where(tf >= 500)[0]
    Yf = Y[:, cols].tocsr()
    n_lab = len(cols); n_drugs = len(data["id_vocab"])
    obs = np.where(np.asarray(Yf.sum(1)).ravel() > 0)[0]          # interacting pairs (have >=1 side effect)
    print(f"model={args.model} dim={args.dim} labels={n_lab} drugs={n_drugs} obs_pairs={len(obs):,}", flush=True)

    # EDGE-level holdout: per label, hold out 10% test + 10% valid of positive entries
    Ytr = Yf.tolil(copy=True)
    test_pos = {}; valid_pos = {}
    for c in range(n_lab):
        rows = Yf.indices[Yf.indptr[0]:0]  # placeholder; use column slice
        rows = Yf[:, c].nonzero()[0]
        if len(rows) < 30:
            continue
        perm = rng.permutation(rows)
        n_te = max(2, int(0.10 * len(rows))); n_va = max(1, int(0.10 * len(rows)))
        te_r, va_r = perm[:n_te], perm[n_te:n_te + n_va]
        for r in np.concatenate([te_r, va_r]):
            Ytr[r, c] = 0
        test_pos[c] = te_r; valid_pos[c] = va_r
    Ytr = Ytr.tocsr()
    ia, ib = d1, d2; B = 8192
    obs_t = obs

    model = KGE(n_drugs, n_lab, args.dim, args.model).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-7)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss()
    # positive TRIPLES (drug_a, side_effect, drug_b) from the edge-holdout training matrix
    Ytr_obs = Ytr[obs_t]
    pr, pc = Ytr_obs.nonzero()
    pos_rows = obs_t[pr]                          # pair-row of each positive edge
    pos_lab = pc.astype(np.int64)                 # side-effect label of each edge
    a_all = ia[torch.tensor(pos_rows, device=dev)]
    b_all = ib[torch.tensor(pos_rows, device=dev)]
    l_all = torch.tensor(pos_lab, device=dev)
    n_pos = len(pos_rows); NB = 16384; NEG = 2     # negatives per positive (drug-corruption)
    print(f"positive edges (triples) = {n_pos:,}", flush=True)

    def train_epoch():
        model.train(); perm = torch.randperm(n_pos, device=dev); tot = 0.0
        one = torch.ones(NB, device=dev); zero = torch.zeros(NB * NEG, device=dev)
        for i in range(0, n_pos, NB):
            idx = perm[i:i + NB]
            a, b, l = a_all[idx], b_all[idx], l_all[idx]
            ps = model.score_triple(a, l, b)
            # corrupt tail (and half the time head) with a random drug -> forces pair-specific signal
            ar = a.repeat(NEG); br = b.repeat(NEG); lr = l.repeat(NEG)
            rndrug = torch.randint(0, n_drugs, (len(ar),), device=dev)
            flip = torch.rand(len(ar), device=dev) < 0.5
            b2 = torch.where(flip, rndrug, br); a2 = torch.where(flip, ar, rndrug)
            ns = model.score_triple(a2, lr, b2)
            loss = bce(ps, one[:len(ps)]) + bce(ns, zero[:len(ns)])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        return tot

    @torch.no_grad()
    def predict():
        model.eval(); P = np.zeros((Yf.shape[0], n_lab), np.float32)
        for i in range(0, len(obs_t), B):
            j = obs_t[i:i + B]; jt = torch.tensor(j, device=dev)
            P[j] = torch.sigmoid(model(ia[jt], ib[jt])).cpu().numpy()
        return P

    @torch.no_grad()
    def score(P, pos_dict, seeds=(1, 2, 3)):
        aus, aps = [], []
        Ydense_col = {}
        for c, pos in pos_dict.items():
            if len(pos) < 2:
                continue
            negpool = np.where(np.asarray(Yf[:, c].todense()).ravel() == 0)[0]  # true non-edges for label c
            per_au, per_ap = [], []
            for s in seeds:
                r = np.random.default_rng(s)
                neg = r.choice(negpool, min(len(pos), len(negpool)), replace=False)
                idx = np.concatenate([pos, neg]); yb = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
                sb = P[idx, c]
                per_au.append(roc_auc_score(yb, sb)); per_ap.append(average_precision_score(yb, sb))
            aus.append(np.mean(per_au)); aps.append(np.mean(per_ap))
        return np.array(aus), np.array(aps)

    t0 = time.time(); best, bad, best_state = -1, 0, None
    for ep in range(args.epochs):
        train_epoch(); sched.step()
        if (ep + 1) % 15 == 0 or ep == 0:
            P = predict(); vau, _ = score(P, valid_pos); m = float(np.median(vau))
            if m > best + 1e-4:
                best, bad, best_state = m, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"  epoch {ep+1} valid median-AUROC={m:.4f}", flush=True)
            if bad >= 6:
                break
    if best_state:
        model.load_state_dict(best_state)
    P = predict(); aus, aps = score(P, test_pos, seeds=(1, 2, 3, 4, 5))
    res = {"model": args.model, "dim": args.dim, "labelset": args.labelset, "protocol": "edge_transductive_10pct",
           "n_eval_labels": int(len(aus)),
           "macro_auroc": float(np.mean(aus)), "median_auroc": float(np.median(aus)),
           "macro_ap": float(np.mean(aps)), "median_ap": float(np.median(aps)),
           "runtime_sec": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"kge_edge_{args.model}_{args.labelset}_d{args.dim}.json").write_text(json.dumps(res, indent=2))
    print("\n=== KGE edge-level (standard benchmark protocol) ===")
    print(json.dumps(res, indent=2))
    print("SOTA SimplE (paper): median AUROC 0.978 / AUPRC 0.971 | Decagon 0.872")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
