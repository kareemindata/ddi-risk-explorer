#!/usr/bin/env python
"""Genuinely stronger model: add a factorization (DistMult-style bilinear) decoder —
the SAME mechanism the tensor-factorization SOTA uses — on top of our multi-modal
drug representation, and train it FOCUSED on frequent labels. Goal: raise the
964-label balanced-protocol AUROC toward the tensor SOTA, honestly.

  score(a,b,l) = base_MLP([ra,rb,|ra-rb|,ra*rb])_l  +  <P·ra ⊙ P·rb, g_l>

base = feature model (generalises to unseen drugs); the bilinear term is a low-rank
drug×drug×label factorization (collaborative signal on the frequent labels).

  python scripts/strong_model.py --labelset top964
  python scripts/strong_model.py --labelset freq500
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
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402
from run_benchmark_protocol import balanced_eval                     # noqa: E402

OUT = ROOT / "artifacts" / "research" / "reports"


class StrongDDIModel(MultiModalDrugModel):
    """Multi-modal drug rep + base MLP head + a low-rank DistMult factorization
    decoder (drug×drug×label collaborative term)."""

    def __init__(self, *a, k=96, **kw):
        super().__init__(*a, **kw)
        n_labels = self.head[-1].out_features
        rep_dim = self.head[0].in_features // 4
        self.proj = nn.Linear(rep_dim, k, bias=False)
        self.label_fac = nn.Parameter(torch.randn(n_labels, k) * 0.02)
        self.fac_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, feats, d1, d2):
        reps = self.drug_reps(feats)
        ra, rb = reps[d1], reps[d2]
        pair = torch.cat([ra, rb, (ra - rb).abs(), ra * rb], dim=-1)
        base = self.head(pair)
        za, zb = self.proj(ra), self.proj(rb)
        fac = (za * zb) @ self.label_fac.t()                 # (B, n_labels) DistMult
        return base + self.fac_scale * fac


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelset", default="top964", choices=["top964", "freq500"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=96)
    ap.add_argument("--id-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    args = ap.parse_args()
    dev = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    data = R.load_everything(dev)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    tr, va, te = R.make_splits(data["cold"], "warm")
    tf = data["band_index"].sort_values("col")["train_freq"].astype(int).to_numpy()
    cols = (np.argsort(-tf)[:964] if args.labelset == "top964" else np.where(tf >= 500)[0])
    cols = np.sort(cols)
    Yf = Y[:, cols].tocsr()
    print(f"labelset={args.labelset} n_labels={len(cols)} device={dev} k={args.k} epochs={args.epochs}", flush=True)

    model = StrongDDIModel(len(data["id_vocab"]), data["n_tokens"], 7, len(cols), k=args.k,
                           id_dim=args.id_dim, dropout=args.dropout).to(dev)
    crit = L.AsymmetricLoss().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    B = 4096

    def epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx; tot = 0.0
        for i in range(0, len(order), B):
            j = order[i:i + B]; jt = torch.tensor(j, device=dev)
            logit = model(feats, d1[jt], d2[jt])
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
            if bad >= 8:
                break
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep+1} val_loss={vl:.2f}", flush=True)
    model.load_state_dict(best_state)
    print(f"trained {ep+1} epochs in {time.time()-t0:.0f}s", flush=True)

    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te), B):
            j = te[i:i + B]; jt = torch.tensor(j, device=dev)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy().astype(np.float32))
    P = np.concatenate(probs); Yte = Yf[te].toarray().astype(np.float32)
    runs = [balanced_eval(P, Yte, list(range(len(cols))), np.random.default_rng(s)) for s in (1, 2, 3, 4, 5)]
    agg = {k: float(np.mean([r[k] for r in runs])) for k in ("macro_auroc", "macro_ap", "micro_auroc", "micro_ap")}
    agg["std_macro_auroc"] = float(np.std([r["macro_auroc"] for r in runs]))
    agg.update({"labelset": args.labelset, "n_labels": len(cols), "k": args.k})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"strong_model_{args.labelset}.json").write_text(json.dumps(agg, indent=2))
    print("\n=== STRONG MODEL (factorization decoder), balanced protocol ===")
    print(json.dumps(agg, indent=2))
    print(f"vs Decagon 0.872 | prior focused ~0.907 | tensor SOTA ~0.98")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
