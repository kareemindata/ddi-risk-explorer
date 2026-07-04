#!/usr/bin/env python
"""PrecisionDDI — benchmark: metabolic DDI prediction, standard metrics + the scaffold-generalization proof.

Task: predict whether a drug pair has a METABOLIC (CYP-mediated) interaction. Positives = DrugBank
metabolic-type pairs; negatives = sampled non-interacting pairs. Drug-disjoint cold split, N seeds.
Models: random floor, popularity, structure (Morgan MLP), enzyme-mechanism (directional inhibitor->
substrate MLP), fused. Metrics: AUROC, AUPRC (mean +/- 95% CI). Plus the CORE claim test: does the
enzyme MECHANISM generalize to NOVEL-scaffold drugs better than structure (which needs similar training
drugs)? -> stratify test pairs by scaffold novelty and compare.
Out: artifacts/research/precision_ddi/metrics.json + figures/*.png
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
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "artifacts" / "research" / "precision_ddi"
FIG = PD / "figures"
DB = ROOT / "data" / "drugbank.tab"
SEEDS = [42, 123, 456, 789, 1000, 7, 11, 2024]
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
SUBCYPS = ["CYP2C9", "CYP2D6", "CYP3A4"]
METAB = re.compile(r"metabolism|serum concentration", re.I)
COL = {"structure": "#0f7b6c", "enzyme": "#b5722a", "fused": "#2a6f97", "popularity": "#8a8f8c", "random": "#c2beb4"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})


def ikey(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.inchi.MolToInchiKey(m)[:14] if m else None


class MLP(nn.Module):
    def __init__(self, fin, h=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(X, y, dev, epochs=60):
    Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    pw = torch.tensor([(len(y) - y.sum()) / max(1, y.sum())], device=dev)
    net = MLP(X.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); n = len(y); idx = np.arange(n); rng = np.random.default_rng(0); net.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, 2048):
            bi = idx[s:s + 2048]; opt.zero_grad(); loss = lf(net(Xt[bi]), yt[bi]); loss.backward(); opt.step()
    net.eval(); return net


def main():
    FIG.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
    subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
    db = pd.read_csv(DB, sep="\t"); db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
    sm = {}
    for c, s in [("ID1", "X1"), ("ID2", "X2")]:
        for d, smi in zip(db[c], db[s]):
            sm.setdefault(d, str(smi).strip('"'))
    drugs, IK = [], {}
    for d, smi in sm.items():
        k = ikey(smi)
        if k and Chem.MolFromSmiles(smi) is not None and any(k in inhib[c] for c in CYPS):
            drugs.append(d); IK[d] = k
    drugs = sorted(drugs); didx = {d: i for i, d in enumerate(drugs)}
    mols = [Chem.MolFromSmiles(sm[d]) for d in drugs]
    FP = np.stack([np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024), np.float32) for m in mols])
    INH = np.array([[inhib[c].get(IK[d], 0) for c in CYPS] for d in drugs], np.float32)
    SUB = np.array([[subs[c].get(IK[d], 0) for c in SUBCYPS] for d in drugs], np.float32)
    subix = [CYPS.index(c) for c in SUBCYPS]
    scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) or f"_{i}" for i, m in enumerate(mols)]
    fpbits = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024) for m in mols]
    from rdkit import DataStructs

    # positives = metabolic DrugBank pairs; candidate negatives = non-interacting pairs
    db2 = db[db.ID1.isin(didx) & db.ID2.isin(didx)]
    pair_meta = defaultdict(bool); interacting = set()
    for a, b, mp in zip(db2.ID1, db2.ID2, db2.Map):
        k = frozenset((a, b)); interacting.add(k)
        if METAB.search(str(mp)):
            pair_meta[k] = True
    pos = [tuple(k) for k, v in pair_meta.items() if v]
    print(f"drugs={len(drugs)} metabolic_positive_pairs={len(pos)}", flush=True)

    def struct_pair(idxs):
        a = np.array([p[0] for p in idxs]); b = np.array([p[1] for p in idxs])
        return np.concatenate([FP[a], FP[b], FP[a] * FP[b]], 1)

    def enz_pair(idxs):
        a = np.array([p[0] for p in idxs]); b = np.array([p[1] for p in idxs])
        ab = INH[a][:, subix] * SUB[b]; ba = INH[b][:, subix] * SUB[a]; both = INH[a] * INH[b]
        tot = np.stack([ab.sum(1), ba.sum(1), np.maximum(ab, ba).sum(1)], 1)
        return np.concatenate([ab, ba, both, tot], 1).astype(np.float32)

    def deg_pair(idxs, deg):
        return np.array([[deg[p[0]] + deg[p[1]], abs(deg[p[0]] - deg[p[1]])] for p in idxs], np.float32)

    res = defaultdict(lambda: {"auroc": [], "auprc": []})
    roc_store = defaultdict(list); pr_store = defaultdict(list)
    scaf_bins = {"similar": defaultdict(list), "novel": defaultdict(list)}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); perm = rng.permutation(len(drugs)); cut = int(0.7 * len(drugs))
        trd, ted = set(perm[:cut]), set(perm[cut:])
        trp = [(didx[a], didx[b]) for a, b in pos if didx[a] in trd and didx[b] in trd]
        tep = [(didx[a], didx[b]) for a, b in pos if didx[a] in ted and didx[b] in ted]

        def neg(drugset, k, exclude):
            ds = np.array(list(drugset)); out = []
            while len(out) < k:
                i, j = rng.choice(ds, 2, replace=False)
                if frozenset((drugs[i], drugs[j])) not in exclude:
                    out.append((i, j))
            return out
        trn = neg(trd, 2 * len(trp), interacting); ten = neg(ted, 2 * len(tep), interacting)
        Xtr_idx = trp + trn; ytr = np.array([1] * len(trp) + [0] * len(trn))
        Xte_idx = tep + ten; yte = np.array([1] * len(tep) + [0] * len(ten))
        deg = np.bincount(np.array([x for p in trp + list(interacting & set()) for x in p] or [0]), minlength=len(drugs)).astype(float)
        deg = np.zeros(len(drugs))
        for a, b in trp:
            deg[a] += 1; deg[b] += 1
        # scaffold novelty of each test drug = max Tanimoto to any train drug
        trd_l = list(trd)
        nov = {}
        for j in ted:
            sims = DataStructs.BulkTanimotoSimilarity(fpbits[j], [fpbits[t] for t in trd_l])
            nov[j] = max(sims) if sims else 0.0
        feats = {"structure": (struct_pair(Xtr_idx), struct_pair(Xte_idx)),
                 "enzyme": (enz_pair(Xtr_idx), enz_pair(Xte_idx)),
                 "fused": (np.concatenate([struct_pair(Xtr_idx), enz_pair(Xtr_idx)], 1),
                           np.concatenate([struct_pair(Xte_idx), enz_pair(Xte_idx)], 1))}
        preds = {}
        for name, (Xtr, Xte) in feats.items():
            net = train(Xtr, ytr, dev)
            with torch.no_grad():
                p = torch.sigmoid(net(torch.tensor(Xte, device=dev))).cpu().numpy()
            preds[name] = p
            res[name]["auroc"].append(roc_auc_score(yte, p)); res[name]["auprc"].append(average_precision_score(yte, p))
            roc_store[name].append((yte, p)); pr_store[name].append((yte, p))
        # baselines
        pr = rng.random(len(yte)); res["random"]["auroc"].append(roc_auc_score(yte, pr)); res["random"]["auprc"].append(average_precision_score(yte, pr))
        pp = deg_pair(Xte_idx, deg)[:, 0]; res["popularity"]["auroc"].append(roc_auc_score(yte, pp)); res["popularity"]["auprc"].append(average_precision_score(yte, pp))
        roc_store["popularity"].append((yte, pp)); roc_store["random"].append((yte, pr))
        # scaffold-generalization: bin test-pair by min scaffold novelty of its two drugs
        pairnov = np.array([min(nov[tep[i][0]], nov[tep[i][1]]) if i < len(tep) else min(nov[ten[i - len(tep)][0]], nov[ten[i - len(tep)][1]]) for i in range(len(Xte_idx))])
        med = np.median(pairnov)
        for bin_name, mask in [("similar", pairnov >= med), ("novel", pairnov < med)]:
            if yte[mask].sum() >= 3 and (1 - yte[mask]).sum() >= 3:
                for name in ["structure", "enzyme"]:
                    scaf_bins[bin_name][name].append(roc_auc_score(yte[mask], preds[name][mask]))
        print(f"  seed {seed} done", flush=True)

    def ci(v):
        v = np.array(v); m = v.mean(); lo, hi = np.percentile([np.mean(np.random.default_rng(i).choice(v, len(v))) for i in range(2000)], [2.5, 97.5])
        return [round(float(m), 4), round(float(lo), 4), round(float(hi), 4)]
    metrics = {m: {"AUROC": ci(res[m]["auroc"]), "AUPRC": ci(res[m]["auprc"])} for m in res}
    scaf_summary = {b: {n: ci(scaf_bins[b][n]) for n in scaf_bins[b]} for b in scaf_bins}
    out = {"_provenance": {"task": "metabolic DDI prediction, drug-disjoint cold, TDC enzyme data", "seeds": len(SEEDS)},
           "n_positive_pairs": len(pos), "metrics": metrics,
           "scaffold_generalization_AUROC": scaf_summary}
    (PD / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # ---- FIGURES ----
    order = ["fused", "structure", "enzyme", "popularity", "random"]
    # 1 ROC
    plt.figure(figsize=(5.2, 5))
    for n in order:
        ys = np.concatenate([y for y, _ in roc_store[n]]); ps = np.concatenate([p for _, p in roc_store[n]])
        fpr, tpr, _ = roc_curve(ys, ps); plt.plot(fpr, tpr, color=COL[n], lw=2, label=f"{n} ({metrics[n]['AUROC'][0]:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="#bbb", lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC — metabolic DDI prediction (cold split)"); plt.legend(fontsize=9, loc="lower right"); plt.tight_layout()
    plt.savefig(FIG / "roc.png"); plt.close()
    # 2 PR
    plt.figure(figsize=(5.2, 5))
    for n in ["fused", "structure", "enzyme"]:
        ys = np.concatenate([y for y, _ in pr_store[n]]); ps = np.concatenate([p for _, p in pr_store[n]])
        pr_, rc_, _ = precision_recall_curve(ys, ps); plt.plot(rc_, pr_, color=COL[n], lw=2, label=f"{n} ({metrics[n]['AUPRC'][0]:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision–Recall"); plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig(FIG / "pr.png"); plt.close()
    # 3 metrics bars
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for k, metric in enumerate(["AUROC", "AUPRC"]):
        names = order; vals = [metrics[n][metric][0] for n in names]
        errs = [[metrics[n][metric][0] - metrics[n][metric][1] for n in names], [metrics[n][metric][2] - metrics[n][metric][0] for n in names]]
        ax[k].bar(range(len(names)), vals, yerr=errs, color=[COL[n] for n in names], capsize=3)
        ax[k].set_xticks(range(len(names))); ax[k].set_xticklabels(names, rotation=25, ha="right"); ax[k].set_title(metric); ax[k].set_ylim(0, 1)
    plt.tight_layout(); plt.savefig(FIG / "metrics_bars.png"); plt.close()
    # 4 scaffold generalization (the proof)
    plt.figure(figsize=(6, 4.4))
    bins = ["similar", "novel"]; x = np.arange(2); w = 0.35
    for k, n in enumerate(["structure", "enzyme"]):
        vals = [scaf_summary[b][n][0] for b in bins]; err = [[scaf_summary[b][n][0] - scaf_summary[b][n][1] for b in bins], [scaf_summary[b][n][2] - scaf_summary[b][n][0] for b in bins]]
        plt.bar(x + (k - .5) * w, vals, w, yerr=err, capsize=4, color=COL[n], label=n)
    plt.xticks(x, ["أدوية شبيهة\n(similar scaffold)", "أدوية جديدة\n(novel scaffold)"]); plt.ylabel("AUROC"); plt.ylim(0.5, 1)
    plt.title("Scaffold generalization: does the mechanism hold on NOVEL drugs?"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "scaffold_generalization.png"); plt.close()
    print("figures written:", [p.name for p in FIG.glob("*.png")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
