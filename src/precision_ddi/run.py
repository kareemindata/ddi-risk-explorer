"""Full experiment: GNN / enzyme / fused DDI models x {warm, cold} splits x 5 random states."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Batch

from .data import DDIDataset
from .models import GNNDDI, EnzymeDDI, FusedDDI

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "research" / "precision_ddi"
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
BS = 8192


class Experiment:
    def __init__(self, require_enzyme=True, hidden=128, layers=3):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ds = DDIDataset(require_enzyme=require_enzyme)
        self.big = Batch.from_data_list([self.ds.graphs[d] for d in self.ds.drugs]).to(self.dev)
        self.hidden, self.layers = hidden, layers
        print(f"drugs={len(self.ds.drugs)} positives={len(self.ds.positives)} enz_dim={self.ds.enz_dim} device={self.dev}", flush=True)

    def _train(self, model, split, kind, seed):
        torch.manual_seed(seed)
        Xtr, ytr = split["train_pairs"], split["train_y"]
        ia = torch.tensor(Xtr[:, 0], device=self.dev); ib = torch.tensor(Xtr[:, 1], device=self.dev)
        y = torch.tensor(ytr, device=self.dev)
        enz = torch.tensor(self.ds.enzyme_features(Xtr), device=self.dev) if kind != "gnn" else None
        pw = torch.tensor([(len(ytr) - ytr.sum()) / max(1, ytr.sum())], device=self.dev)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        n = len(ytr); rng = np.random.default_rng(seed)
        model.train()
        for ep in range(EPOCHS):
            order = rng.permutation(n); tot = 0.0
            for s in range(0, n, BS):
                bi = order[s:s + BS]; bt = torch.tensor(bi, device=self.dev)
                opt.zero_grad()
                if kind == "enzyme":
                    logit = model(enz[bt])
                else:
                    emb = model.embed_all(self.big)
                    logit = model(emb, ia[bt], ib[bt]) if kind == "gnn" else model(emb, ia[bt], ib[bt], enz[bt])
                loss = lossf(logit, y[bt]); loss.backward(); opt.step(); tot += float(loss)
            if (ep + 1) % 50 == 0:
                print(f"      {kind} epoch {ep + 1}/{EPOCHS} loss={tot:.2f}", flush=True)
        return model

    @torch.no_grad()
    def _eval(self, model, split, kind):
        model.eval()
        Xte, yte = split["test_pairs"], split["test_y"]
        ia = torch.tensor(Xte[:, 0], device=self.dev); ib = torch.tensor(Xte[:, 1], device=self.dev)
        if kind == "enzyme":
            p = torch.sigmoid(model(torch.tensor(self.ds.enzyme_features(Xte), device=self.dev)))
        else:
            emb = model.embed_all(self.big)
            enz = torch.tensor(self.ds.enzyme_features(Xte), device=self.dev)
            logit = model(emb, ia, ib) if kind == "gnn" else model(emb, ia, ib, enz)
            p = torch.sigmoid(logit)
        p = p.cpu().numpy()
        return roc_auc_score(yte, p), average_precision_score(yte, p)

    def _make(self, kind):
        if kind == "gnn":
            return GNNDDI(self.hidden, self.layers).to(self.dev)
        if kind == "enzyme":
            return EnzymeDDI(self.ds.enz_dim, self.hidden).to(self.dev)
        return FusedDDI(self.ds.enz_dim, self.hidden, self.layers).to(self.dev)

    def run(self, models=("gnn", "enzyme", "fused")):
        res = {sp: {k: {"auroc": [], "auprc": []} for k in models} for sp in ["warm", "cold"]}
        for sp in ["warm", "cold"]:
            for seed in SEEDS:
                split = self.ds.warm_split(seed) if sp == "warm" else self.ds.cold_split(seed)
                print(f"  [{sp}] seed {seed}: train {len(split['train_y']):,} test {len(split['test_y']):,}", flush=True)
                for kind in models:
                    m = self._make(kind)
                    self._train(m, split, kind, seed)
                    au, ap = self._eval(m, split, kind)
                    res[sp][kind]["auroc"].append(au); res[sp][kind]["auprc"].append(ap)
                    print(f"  [{sp}] seed {seed} {kind}: AUROC={au:.3f} AUPRC={ap:.3f}", flush=True)
        return res


def summarize(res):
    def stat(v):
        v = np.array(v); m, sd = float(v.mean()), float(v.std())
        return {"mean": round(m, 4), "std": round(sd, 4), "ci95": [round(m - 1.96 * sd / len(v) ** .5, 4), round(m + 1.96 * sd / len(v) ** .5, 4)]}
    return {sp: {k: {"AUROC": stat(res[sp][k]["auroc"]), "AUPRC": stat(res[sp][k]["auprc"])} for k in res[sp]} for sp in res}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # (A) FULL scale: ALL DrugBank drugs with a molecular graph, ALL interacting pairs, structure GNN.
    print("===== (A) FULL-DATA GNN benchmark: all drugs, all pairs, 200 epochs, 5 seeds =====", flush=True)
    full = Experiment(require_enzyme=False)
    res_full = full.run(models=("gnn",))
    (OUT / "gnn_results_full.json").write_text(json.dumps(
        {"_provenance": {"scope": "ALL drugs with molecular graph; ALL interacting pairs; NO enzyme filter",
                         "seeds": SEEDS, "epochs": EPOCHS, "n_drugs": len(full.ds.drugs),
                         "n_positive_pairs": len(full.ds.positives)},
         "results": summarize(res_full), "raw": res_full}, indent=2))
    print("FULL:", json.dumps(summarize(res_full), indent=2), flush=True)
    # (B) mechanism comparison on the enzyme-covered subset (mechanism data only exists there).
    print("===== (B) MECHANISM comparison (enzyme-covered subset): GNN vs enzyme vs fused =====", flush=True)
    sub = Experiment(require_enzyme=True)
    res_sub = sub.run(models=("gnn", "enzyme", "fused"))
    (OUT / "gnn_results.json").write_text(json.dumps(
        {"_provenance": {"scope": "drugs with molecular graph AND CYP enzyme data (mechanism comparison)",
                         "seeds": SEEDS, "epochs": EPOCHS, "n_drugs": len(sub.ds.drugs),
                         "n_positive_pairs": len(sub.ds.positives)},
         "results": summarize(res_sub), "raw": res_sub}, indent=2))
    print("SUBSET:", json.dumps(summarize(res_sub), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
