#!/usr/bin/env python
"""Does adding substructure co-attention to the FULL multi-modal model improve the
real strict-cold numbers? Clean ablation on the same strict both-unseen split:
  mm      : multi-modal drug rep (graph-emb + id + name + category) -> pair -> head
  mm+sub  : same PLUS a live-GINE substructure co-attention interaction vector

Trains warm and cold separately (early-stop on same-split val AUROC), reports test
AUROC on a focused frequent-label set. Real numbers only.

  python scripts/multimodal_substruct.py --labels 300 --epochs 120
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as R                                    # noqa: E402
import run_enzyme_layered as E                                        # noqa: E402
from substructure_ddi import GINEstack, pool_layers, build_graphs     # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402
from src.ddi_risk_explorer.research import losses as L               # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig     # noqa: E402
OUT = ROOT / "artifacts" / "research" / "reports"


class MMSub(nn.Module):
    def __init__(self, n_drugs, n_tokens, n_cat, n_labels, use_sub, hidden=256, rep_dim=128,
                 sub_hidden=128, layers=4):
        super().__init__()
        self.mm = MultiModalDrugModel(n_drugs, n_tokens, n_cat, n_labels, rep_dim=rep_dim)
        self.use_sub = use_sub
        in_dim = rep_dim * 4
        if use_sub:
            self.gine = GINEstack(sub_hidden, layers)
            self.Wq = nn.Linear(sub_hidden, sub_hidden, bias=False)
            self.Wk = nn.Linear(sub_hidden, sub_hidden, bias=False)
            self.sub_hidden = sub_hidden
            in_dim += sub_hidden
        self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ELU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, n_labels))

    def drug_reps(self, feats):
        return self.mm.drug_reps(feats)

    def sub_reps(self, big):
        per, bmap = self.gine(big)
        S = pool_layers(per, bmap, big.num_graphs)               # (n_graph, layers, hidden)
        return torch.cat([S, torch.zeros(1, S.shape[1], S.shape[2], device=S.device)], 0)  # +dummy row

    def forward(self, reps, S, a, b, ga, gb, hg):
        ra, rb = reps[a], reps[b]
        pair = torch.cat([ra, rb, (ra - rb).abs(), ra * rb], dim=-1)
        if self.use_sub:
            SA, SB = S[ga], S[gb]                                  # (batch, layers, hidden)
            att = torch.softmax(self.Wq(SA) @ self.Wk(SB).transpose(1, 2) / self.sub_hidden ** 0.5, -1)
            att2 = torch.softmax(self.Wq(SB) @ self.Wk(SA).transpose(1, 2) / self.sub_hidden ** 0.5, -1)
            inter = ((att @ SB).mean(1) * (att2 @ SA).mean(1)) * hg.unsqueeze(-1)   # 0 if a graph missing
            pair = torch.cat([pair, inter], dim=-1)
        return self.head(pair)


def run_split(arm, split, data, cols, feats, big, remap, tr, va, te, dev, epochs):
    Y = data["Y"]; d1 = data["d1"].cpu().numpy(); d2 = data["d2"].cpu().numpy()
    Yf = Y[:, cols].tocsr(); n_lab = len(cols)
    use_sub = (arm == "mm+sub")
    dummy = big.num_graphs
    ga = np.where(remap[d1] >= 0, remap[d1], dummy)
    gb = np.where(remap[d2] >= 0, remap[d2], dummy)
    hg = ((remap[d1] >= 0) & (remap[d2] >= 0)).astype(np.float32)
    ga = torch.tensor(ga, device=dev); gb = torch.tensor(gb, device=dev)
    hg = torch.tensor(hg, device=dev); d1t = torch.tensor(d1, device=dev); d2t = torch.tensor(d2, device=dev)
    model = MMSub(len(data["id_vocab"]), data["n_tokens"], 7, n_lab, use_sub).to(dev)
    crit = L.AsymmetricLoss().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    B = 4096

    def epoch(rows, train):
        model.train() if train else model.eval()
        order = np.random.permutation(rows) if train else rows
        for i in range(0, len(order), B):
            j = order[i:i + B]; jt = torch.tensor(j, device=dev)
            reps = model.drug_reps(feats)
            S = model.sub_reps(big) if use_sub else None
            logit = model(reps, S, d1t[jt], d2t[jt], ga[jt], gb[jt], hg[jt])
            yb = torch.tensor(Yf[j].toarray(), dtype=torch.float32, device=dev)
            loss = crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def evalr(rows):
        model.eval(); reps = model.drug_reps(feats); S = model.sub_reps(big) if use_sub else None
        ps = []
        for i in range(0, len(rows), B):
            j = rows[i:i + B]; jt = torch.tensor(j, device=dev)
            ps.append(torch.sigmoid(model(reps, S, d1t[jt], d2t[jt], ga[jt], gb[jt], hg[jt])).cpu().numpy())
        P = np.concatenate(ps); Yt = Yf[rows].toarray()
        au = [roc_auc_score(Yt[:, c], P[:, c]) for c in range(n_lab) if 0 < Yt[:, c].sum() < len(Yt)]
        return float(np.mean(au)) if au else float("nan")

    va_sub = va[:8000]; best, bad, bs, bep = -1, 0, None, 0
    for ep in range(epochs):
        epoch(tr, True)
        if ep < 2 or (ep + 1) % 5 == 0:
            vau = evalr(va_sub)
            print(f"    [{arm}/{split}] epoch {ep+1} val-AUROC={vau:.4f}", flush=True)
            if vau > best + 1e-4:
                best, bad, bs, bep = vau, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep + 1
            else:
                bad += 1
                if bad >= 6:
                    break
    if bs:
        model.load_state_dict(bs)
    return {"test_auroc": evalr(te), "best_epoch": bep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    dev = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    data = R.load_everything(dev); feats = data["feats"]
    tf = data["band_index"].sort_values("col")["train_freq"].astype(int).to_numpy()
    cols = np.sort(np.argsort(-tf)[:args.labels])
    drugs = E.load_drug_universe()
    graphs, has = build_graphs(data["id_vocab"], dev)
    gi = sorted(graphs); big = Batch.from_data_list([graphs[d] for d in gi]).to(dev)
    remap = np.full(len(has), -1)
    for k, d in enumerate(gi): remap[d] = k
    ctr, cva, cte = E.strict_cold_rows(data["pairs"], drugs, 42)
    wtr, wva, wte = E.warm_rows_full(len(data["pairs"]), 42)
    print(f"graphs {int(has.sum())}/{len(has)} | labels={len(cols)}", flush=True)
    res = {}
    for arm in ["mm", "mm+sub"]:
        t0 = time.time()
        warm = run_split(arm, "warm", data, cols, feats, big, remap, wtr, wva, wte, dev, args.epochs)
        cold = run_split(arm, "cold", data, cols, feats, big, remap, ctr, cva, cte, dev, args.epochs)
        res[arm] = {"warm_auroc": warm["test_auroc"], "cold_auroc": cold["test_auroc"],
                    "runtime_sec": round(time.time() - t0, 1)}
        print(f"[{arm}] warm={warm['test_auroc']:.4f} cold={cold['test_auroc']:.4f} {res[arm]['runtime_sec']}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "multimodal_substruct.json").write_text(json.dumps(res, indent=2))
    if "mm" in res and "mm+sub" in res:
        print(f"\n=> substructure added to multi-modal: warm {res['mm+sub']['warm_auroc']-res['mm']['warm_auroc']:+.4f}, "
              f"cold {res['mm+sub']['cold_auroc']-res['mm']['cold_auroc']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
