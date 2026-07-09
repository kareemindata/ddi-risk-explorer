#!/usr/bin/env python
"""Substructure–substructure interaction for the COLD split (SSI-DDI / SA-DDI idea):
instead of pooling each molecule to one vector, keep multi-scale substructure vectors
(one per GINE layer) and let the two drugs' substructures INTERACT via co-attention.
The bet (from the literature): substructure-level interaction transfers across drugs
that share chemical motifs, so it generalises better to UNSEEN drugs.

Controlled A/B on the SAME strict both-drugs-unseen split, graph-available pairs only:
  baseline    : live GINE -> pooled drug vector -> pair [a,b,|a-b|,a*b] -> head
  substructure: live GINE -> per-layer substructure vectors -> co-attention -> head

Reports cold (and warm) micro-AUROC on a frequent-label set. Real numbers only.

  python scripts/substructure_ddi.py --arm both --labels 500
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as R                                    # noqa: E402
import run_enzyme_layered as E                                        # noqa: E402
from src.precision_ddi.graph import mol_to_graph, ATOM_DIM, BOND_DIM  # noqa: E402
from src.ddi_risk_explorer.research import losses as L               # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig     # noqa: E402
OUT = ROOT / "artifacts" / "research" / "reports"


class GINEstack(nn.Module):
    """GINE that returns node embeddings after EACH layer (multi-scale substructures)."""
    def __init__(self, hidden=128, layers=4, dropout=0.1):
        super().__init__()
        self.atom = nn.Linear(ATOM_DIM, hidden)
        self.convs = nn.ModuleList(); self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=BOND_DIM, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden))
        self.drop = nn.Dropout(dropout); self.hidden = hidden; self.layers = layers

    def forward(self, batch):
        x = self.atom(batch.x); per_layer = []
        for conv, norm in zip(self.convs, self.norms):
            x = self.drop(torch.relu(norm(conv(x, batch.edge_index, batch.edge_attr)))) + x
            per_layer.append(x)
        return per_layer, batch.batch          # list of (N_nodes, hidden), node->graph map


def pool_layers(per_layer, bmap, n_graphs):
    """Per drug: one L2-normalised substructure vector per GINE layer (size-invariant)."""
    subs = [torch.nn.functional.normalize(global_mean_pool(x, bmap, size=n_graphs), dim=-1)
            for x in per_layer]
    return torch.stack(subs, dim=1)             # (n_graphs, layers, hidden)


class BaselineDDI(nn.Module):
    def __init__(self, n_labels, hidden=128, layers=4):
        super().__init__()
        self.enc = GINEstack(hidden, layers)
        self.head = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, n_labels))

    def embed(self, big):
        per, bmap = self.enc(big)
        return torch.nn.functional.normalize(                        # size-invariant, bounded
            global_mean_pool(per[-1], bmap, size=big.num_graphs), dim=-1)

    def forward(self, D, a, b):
        ra, rb = D[a], D[b]
        return self.head(torch.cat([ra, rb, (ra - rb).abs(), ra * rb], -1))


class SubstructDDI(nn.Module):
    """Co-attention between the two drugs' per-layer substructure vectors."""
    def __init__(self, n_labels, hidden=128, layers=4):
        super().__init__()
        self.enc = GINEstack(hidden, layers)
        self.Wq = nn.Linear(hidden, hidden, bias=False)
        self.Wk = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, n_labels))
        self.hidden = hidden

    def embed(self, big):
        per, bmap = self.enc(big)
        return pool_layers(per, bmap, big.num_graphs)     # (n_graphs, layers, hidden)

    def forward(self, D, a, b):
        A, B = D[a], D[b]                                  # (batch, layers, hidden)
        # co-attention: each A-substructure attends to B-substructures and vice versa
        att = torch.softmax((self.Wq(A) @ self.Wk(B).transpose(1, 2)) / self.hidden ** 0.5, dim=-1)
        A2 = att @ B                                       # A informed by B
        att2 = torch.softmax((self.Wq(B) @ self.Wk(A).transpose(1, 2)) / self.hidden ** 0.5, dim=-1)
        B2 = att2 @ A
        a_vec = A2.mean(1); b_vec = B2.mean(1)             # (batch, hidden)
        inter = (a_vec * b_vec)
        return self.head(torch.cat([a_vec, b_vec, inter], -1))


def build_graphs(id_vocab, dev):
    smap = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    smi = dict(zip(smap.rxnorm_id, smap.smiles))
    ids = list(id_vocab.keys()); graphs = {}; has = np.zeros(len(ids), bool)
    for i, d in enumerate(ids):
        s = smi.get(d)
        if isinstance(s, str):
            g = mol_to_graph(s)
            if g is not None:
                graphs[i] = g; has[i] = True
    return graphs, has


def run_split(arm, split, data, cols, graphs, has, tr, va, te, dev, epochs=100):
    """One CLEAN training on `tr`, early-stop on `va` AUROC (same split), evaluate `te`.
    warm: train warm-train, test warm-test (seen drugs).  cold: train cold-train, test
    cold-test (both drugs unseen). This is the only correct warm-vs-cold comparison."""
    Y = data["Y"]; d1 = data["d1"].cpu().numpy(); d2 = data["d2"].cpu().numpy()
    Yf = Y[:, cols].tocsr(); n_lab = len(cols)
    ok = has[d1] & has[d2]
    def flt(rows): return rows[ok[rows]]
    tr, va, te = flt(tr), flt(va), flt(te)
    gi = sorted(graphs); big = Batch.from_data_list([graphs[d] for d in gi]).to(dev)
    remap = np.full(len(has), -1)
    for k, d in enumerate(gi): remap[d] = k
    Model = BaselineDDI if arm == "baseline" else SubstructDDI
    model = Model(n_lab).to(dev)
    crit = L.AsymmetricLoss().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    ia = torch.tensor(remap[d1], device=dev); ib = torch.tensor(remap[d2], device=dev)
    B = 4096

    def epoch(rows, train):
        model.train() if train else model.eval()
        order = np.random.permutation(rows) if train else rows
        for i in range(0, len(order), B):
            j = order[i:i + B]; jt = torch.tensor(j, device=dev)
            D = model.embed(big)
            logit = model(D, ia[jt], ib[jt])
            yb = torch.tensor(Yf[j].toarray(), dtype=torch.float32, device=dev)
            loss = crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def evalr(rows):
        model.eval(); D = model.embed(big); ps = []
        for i in range(0, len(rows), B):
            j = rows[i:i + B]; jt = torch.tensor(j, device=dev)
            ps.append(torch.sigmoid(model(D, ia[jt], ib[jt])).cpu().numpy())
        P = np.concatenate(ps); Yt = Yf[rows].toarray()
        au = [roc_auc_score(Yt[:, c], P[:, c]) for c in range(n_lab) if 0 < Yt[:, c].sum() < len(Yt)]
        return float(np.mean(au)) if au else float("nan")

    va_sub = va[:8000]
    best, bad, bs, best_ep = -1, 0, None, 0
    for ep in range(epochs):
        epoch(tr, True)
        if ep < 2 or (ep + 1) % 5 == 0:
            vau = evalr(va_sub)
            print(f"    [{arm}/{split}] epoch {ep+1} val-AUROC={vau:.4f}", flush=True)
            if vau > best + 1e-4:
                best, bad, bs, best_ep = vau, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep + 1
            else:
                bad += 1
                if bad >= 6:
                    break
    if bs:
        model.load_state_dict(bs)
    return {"test_auroc": evalr(te), "val_auroc": best, "best_epoch": best_ep, "n_test": int(len(te))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both", choices=["baseline", "substructure", "both"])
    ap.add_argument("--labels", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    dev = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    data = R.load_everything(dev)
    tf = data["band_index"].sort_values("col")["train_freq"].astype(int).to_numpy()
    cols = np.sort(np.argsort(-tf)[:args.labels])
    drugs = E.load_drug_universe()
    graphs, has = build_graphs(data["id_vocab"], dev)
    print(f"graphs for {int(has.sum())}/{len(has)} drugs; labels={len(cols)}", flush=True)
    # strict cold split (both drugs unseen) AND a separate warm split (seen drugs), seed 42
    ctr, cva, cte = E.strict_cold_rows(data["pairs"], drugs, 42)
    wtr, wva, wte = E.warm_rows_full(len(data["pairs"]), 42)
    res = {}
    arms = ["baseline", "substructure"] if args.arm == "both" else [args.arm]
    for arm in arms:
        t0 = time.time()
        warm = run_split(arm, "warm", data, cols, graphs, has, wtr, wva, wte, dev, args.epochs)
        cold = run_split(arm, "cold", data, cols, graphs, has, ctr, cva, cte, dev, args.epochs)
        res[arm] = {"warm_auroc": warm["test_auroc"], "cold_auroc": cold["test_auroc"],
                    "warm_best_epoch": warm["best_epoch"], "cold_best_epoch": cold["best_epoch"],
                    "n_labels": len(cols), "runtime_sec": round(time.time() - t0, 1)}
        print(f"[{arm}] warm-AUROC={warm['test_auroc']:.4f} (ep{warm['best_epoch']})  "
              f"cold-AUROC={cold['test_auroc']:.4f} (ep{cold['best_epoch']})  {res[arm]['runtime_sec']}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "substructure_ddi.json").write_text(json.dumps(res, indent=2))
    if "baseline" in res and "substructure" in res:
        print(f"\n=> substructure vs pooled: warm {res['substructure']['warm_auroc']-res['baseline']['warm_auroc']:+.4f}, "
              f"cold {res['substructure']['cold_auroc']-res['baseline']['cold_auroc']:+.4f}")
    print("wrote", OUT / "substructure_ddi.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
