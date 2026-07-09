#!/usr/bin/env python
"""SimplE tensor factorization for the polypharmacy benchmark — the published SOTA
method (Fast Polypharmacy Side Effect Prediction Using Tensor Factorisation,
Bioinformatics 2024; SimplE median AUROC 0.978). Transductive (warm) — the exact
setting that benchmark uses.

SimplE: each drug has a head (h) and tail (t) embedding; each side-effect a relation
(r) and its inverse (ri). score(a, l, b) = 0.5(<h_a, r_l, t_b> + <h_b, ri_l, t_a>).
This asymmetric CP decomposition is strictly more expressive than DistMult.

Reports per-side-effect AUROC/AP under the balanced 1:1 protocol, aggregated as BOTH
mean (macro) and MEDIAN (what the SOTA paper reports).

  python scripts/simple_kge.py --dim 256 --labelset top964
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as R                                    # noqa: E402
from src.ddi_risk_explorer.research import losses as L               # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig     # noqa: E402
OUT = ROOT / "artifacts" / "research" / "reports"


class SimplE(nn.Module):
    def __init__(self, n_drugs, n_labels, dim=256):
        super().__init__()
        self.h = nn.Embedding(n_drugs, dim)
        self.t = nn.Embedding(n_drugs, dim)
        self.r = nn.Embedding(n_labels, dim)
        self.ri = nn.Embedding(n_labels, dim)
        for e in (self.h, self.t, self.r, self.ri):
            nn.init.normal_(e.weight, std=0.05)

    def forward(self, a, b):
        ha, ta = self.h(a), self.t(a)
        hb, tb = self.h(b), self.t(b)
        s1 = (ha * tb) @ self.r.weight.t()
        s2 = (hb * ta) @ self.ri.weight.t()
        return 0.5 * (s1 + s2)


def balanced_per_label(P, Y, rng, min_pos=10):
    aus, aps = [], []
    for c in range(Y.shape[1]):
        yc = Y[:, c]; pos = np.where(yc == 1)[0]; neg = np.where(yc == 0)[0]
        k = min(len(pos), len(neg))
        if k < min_pos:
            continue
        ps = rng.choice(pos, k, replace=False) if len(pos) > k else pos
        ng = rng.choice(neg, k, replace=False)
        idx = np.concatenate([ps, ng]); yb = np.concatenate([np.ones(k), np.zeros(k)])
        sb = P[idx, c]
        aus.append(roc_auc_score(yb, sb)); aps.append(average_precision_score(yb, sb))
    return np.array(aus), np.array(aps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--labelset", default="top964", choices=["top964", "freq500", "all"])
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-6)
    args = ap.parse_args()
    dev = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    data = R.load_everything(dev)
    Y, d1, d2 = data["Y"], data["d1"], data["d2"]
    tr, va, te = R.make_splits(data["cold"], "warm")
    tf = data["band_index"].sort_values("col")["train_freq"].astype(int).to_numpy()
    if args.labelset == "top964":
        cols = np.sort(np.argsort(-tf)[:964])
    elif args.labelset == "freq500":
        cols = np.where(tf >= 500)[0]
    else:
        cols = np.arange(Y.shape[1])
    Yf = Y[:, cols].tocsr()
    n_drugs = len(data["id_vocab"]); n_lab = len(cols)
    print(f"SimplE dim={args.dim} labels={n_lab} drugs={n_drugs} device={dev}", flush=True)

    model = SimplE(n_drugs, n_lab, args.dim).to(dev)
    crit = L.AsymmetricLoss().to(dev)          # handles the multi-label imbalance (plain BCE collapses)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ia = d1; ib = d2; B = 8192

    def epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx; tot = 0.0
        for i in range(0, len(order), B):
            j = order[i:i + B]; jt = torch.tensor(j, device=dev)
            logit = model(ia[jt], ib[jt])
            yb = torch.tensor(Yf[j].toarray(), dtype=torch.float32, device=dev)
            loss = crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    t0 = time.time(); best, bad, best_state = 1e9, 0, None
    for ep in range(args.epochs):
        epoch(tr, True)
        with torch.no_grad():
            vl = epoch(va, False)
        sched.step()
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
        if (ep + 1) % 20 == 0:
            print(f"  epoch {ep+1} val_loss={vl:.3f}", flush=True)
    model.load_state_dict(best_state)
    print(f"trained {ep+1} epochs in {time.time()-t0:.0f}s", flush=True)

    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te), B):
            j = te[i:i + B]; jt = torch.tensor(j, device=dev)
            probs.append(torch.sigmoid(model(ia[jt], ib[jt])).cpu().numpy().astype(np.float32))
    P = np.concatenate(probs); Yte = Yf[te].toarray().astype(np.float32)
    aus_all, aps_all = [], []
    for s in (1, 2, 3, 4, 5):
        aus, aps = balanced_per_label(P, Yte, np.random.default_rng(s))
        aus_all.append(aus); aps_all.append(aps)
    AUS = np.mean(aus_all, axis=0); APS = np.mean(aps_all, axis=0)   # per-label mean over neg-seeds
    res = {"model": "SimplE", "dim": args.dim, "labelset": args.labelset, "n_eval_labels": int(len(AUS)),
           "macro_auroc": float(np.mean(AUS)), "median_auroc": float(np.median(AUS)),
           "macro_ap": float(np.mean(APS)), "median_ap": float(np.median(APS))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"simple_kge_{args.labelset}_d{args.dim}.json").write_text(json.dumps(res, indent=2))
    print("\n=== SimplE (balanced protocol) ===")
    print(json.dumps(res, indent=2))
    print("SOTA (paper): median AUROC 0.978 / AUPRC 0.971 | Decagon 0.872 | our DistMult 0.921")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
