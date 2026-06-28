#!/usr/bin/env python
"""Phase 5.5M-F/G — molecular/bond-aware rescue models, strict drug-disjoint cold.

MB1 = ASL + explicit molecular PAIR features (Tanimoto + descriptor diff/product + functional-group
       co-occurrence) on top of the existing GINE-aware encoder ("more features"; ~ what ASL has).
MB2 = molecular-ANCHOR transfer: each serious-rare label's logit is refined by the base model's
       logits for its molecularly-similar same-organ-group common/mid source labels (the real test
       of structure-grounded knowledge transfer). Per-label learned gate; bias-leak-safe.
M3  = ASL re-run on the SAME splits (paired baseline).

Reuses phase5_strict_train (Ctx / prep_split / evaluate_rows / predict / baselines). Dev splits for
selection; final holdout run once. Every row carries the Phase-4 schema.

Modes: dev | final   (--models MB1,MB2,M3)
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
import phase3_5_build_strict_cold_split as B  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402
from src.ddi_risk_explorer.research.losses import AsymmetricLoss  # noqa: E402

MK = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_knowledge"
MF = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_features"
OUT = ROOT / "artifacts" / "research" / "phase5_5m" / "evaluation"
DESC_COLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
             "aromatic_rings", "heteroatoms", "fraction_csp3", "formal_charge", "n_atoms", "n_bonds",
             "single_bonds", "double_bonds", "triple_bonds", "aromatic_bonds"]


class MolFeats:
    def __init__(self, ctx):
        dev = ctx.device
        desc = pd.read_csv(MK / "drug_molecular_descriptors.csv", dtype={"drug_id": str})
        fg_cols = [c for c in desc.columns if c.startswith("fg_")]
        n = ctx.n_drugs
        D = np.zeros((n, len(DESC_COLS)), np.float32); FGm = np.zeros((n, len(fg_cols)), np.float32)
        has = np.zeros(n, np.float32)
        fp = np.load(MF / "molecular_fingerprints.npz", allow_pickle=True)
        fid = {d: i for i, d in enumerate(fp["ids"])}
        MO = np.zeros((n, fp["morgan"].shape[1]), np.float32)
        for r in desc.itertuples():
            row = ctx.row_of.get(r.drug_id)
            if row is None:
                continue
            D[row] = [getattr(r, c) for c in DESC_COLS]; has[row] = 1.0
            FGm[row] = [getattr(r, c) for c in fg_cols]
            if r.drug_id in fid:
                MO[row] = fp["morgan"][fid[r.drug_id]]
        mu, sd = D[has > 0].mean(0), D[has > 0].std(0) + 1e-6
        D = (D - mu) / sd * has[:, None]                       # standardized, 0 for non-mol
        self.D = torch.tensor(D, device=dev); self.FG = torch.tensor(FGm, device=dev)
        self.MO = torch.tensor(MO, device=dev); self.has = torch.tensor(has, device=dev)
        self.dim = 1 + len(DESC_COLS) * 2 + len(fg_cols) + 1   # tanimoto + |d|+d*d + fg_cooc + has_pair

    def pair(self, d1, d2):
        a, b = self.MO[d1], self.MO[d2]
        inter = (a * b).sum(1); tan = inter / (a.sum(1) + b.sum(1) - inter + 1e-6)
        D1, D2 = self.D[d1], self.D[d2]
        fg = self.FG[d1] * self.FG[d2]
        hp = (self.has[d1] * self.has[d2]).unsqueeze(1)
        return torch.cat([tan.unsqueeze(1), (D1 - D2).abs(), D1 * D2, fg, hp], dim=1)


class MB1(nn.Module):
    """ASL encoder pair-rep + molecular pair features -> head."""
    def __init__(self, ctx, mol):
        super().__init__()
        self.enc = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels)
        self.mol = mol
        self.head = nn.Sequential(nn.Linear(128 * 4 + mol.dim, 512), nn.LayerNorm(512), nn.ELU(),
                                  nn.Dropout(0.2), nn.Linear(512, 256), nn.LayerNorm(256), nn.ELU(),
                                  nn.Dropout(0.2), nn.Linear(256, ctx.n_labels))

    def forward(self, feats, d1, d2):
        reps = self.enc.drug_reps(feats); r1, r2 = reps[d1], reps[d2]
        pr = torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], dim=-1)
        return self.head(torch.cat([pr, self.mol.pair(d1, d2)], dim=-1))


class MB2(nn.Module):
    """MB1 base + serious-rare anchor transfer: refined_sr = base_sr + gate * mean(base[anchor sources])."""
    def __init__(self, ctx, mol, sr_cols, anchor_idx):
        super().__init__()
        self.base = MB1(ctx, mol)
        self.register_buffer("sr_cols", torch.tensor(sr_cols, dtype=torch.long))
        self.register_buffer("anchor", torch.tensor(anchor_idx, dtype=torch.long))  # (n_sr, K)
        self.gate = nn.Parameter(torch.zeros(len(sr_cols)))   # per-sr-label learned transfer gate

    def forward(self, feats, d1, d2):
        L = self.base(feats, d1, d2)                          # (B, n_labels)
        anchor_logits = L[:, self.anchor].mean(dim=2)         # (B, n_sr)
        L = L.clone()
        L[:, self.sr_cols] = L[:, self.sr_cols] + self.gate * anchor_logits
        return L


def train(ctx, model, feats, tr, va, loss_fn, epochs=22, patience=5):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5); BS = 4096
    best, bad, bs = 1e9, 0, None

    def ep(idx, tn):
        model.train() if tn else model.eval()
        order = np.random.permutation(idx) if tn else idx; tot = 0.0
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; jt = torch.tensor(j, device=ctx.device)
            yb = torch.tensor(ctx.Y[j].toarray(), dtype=torch.float32, device=ctx.device)
            loss = loss_fn(model(feats, ctx.d1[jt], ctx.d2[jt]), yb)
            if tn:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot
    for e in range(epochs):
        ep(tr, True)
        with torch.no_grad():
            vl = ep(va, False)
        if vl < best - 1e-5:
            best, bad, bs = vl, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if bs:
        model.load_state_dict(bs)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dev", "final"])
    ap.add_argument("--models", default="M3,MB1,MB2")
    ap.add_argument("--epochs", type=int, default=22)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); mol = MolFeats(ctx); t0 = time.time()
    seeds = T.__dict__  # noqa
    SEEDS = {"dev": [7, 77, 777], "final": [2024, 4096, 8192]}[a.mode]

    # anchor map (serious-rare col -> top source cols), built in 5.5M-D
    amap = pd.read_csv(MK / "serious_rare_molecular_anchor_map.csv")
    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    col_of = dict(zip(li.meddra_id.astype(str), li.col))

    rows = []
    for s in SEEDS:
        spec = {"ratio": "A_70_15_15", "mode": "label_blind_random", "seed": s}
        sid = f"A_70_15_15|label_blind_random|s{s}"
        part = B.partition_drugs(ctx.drugs, spec["mode"], B.RATIOS[spec["ratio"]], s)
        tr, va, te = ctx.pair_rows(part)
        prep = T.prep_split(ctx, tr, va, te)
        sr_cols = np.where(prep["sr"] & (prep["ef"] > 0))[0]   # serious-rare evaluable this split
        # anchor index for these sr cols (top-3 source cols; pad with own col)
        a_by_sr = {}
        for r in amap.itertuples():
            c = col_of.get(str(r.sr_meddra_id))
            if c is None:
                continue
            src = [int(x) for x in str(r.top_source_cols).split(";") if x != "" and x != "nan"]
            a_by_sr[c] = (src + [c, c, c])[:3]
        anchor_idx = np.array([a_by_sr.get(int(c), [int(c)] * 3) for c in sr_cols], dtype=np.int64)
        es = "strict_drug_disjoint_cold" if a.mode == "final" else "strict_drug_disjoint_cold_reference"
        for mn in a.models.split(","):
            torch.manual_seed(42); np.random.seed(42)
            if mn == "M9":   # failed frequency-transfer baseline, re-run on the SAME splits (two-phase)
                m = T.make_model("layered", True, ctx.n_drugs, prep["layer_cols"], ctx)
                m = T.train(ctx, m, ctx.feats, tr, va, ctx.Y, AsymmetricLoss().to(dev),
                            "layered", prep["layer_cols"], a.epochs, patience=5)
                P = T.predict(ctx, m, ctx.feats, te)
                rows += T.evaluate_rows(ctx, "phase5_5m", mn, "rescue", es, sid, "label_blind_random", s, P, prep)
                del m
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            if mn == "M3":
                m = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels).to(dev)
            elif mn == "MB1":
                m = MB1(ctx, mol).to(dev)
            else:
                m = MB2(ctx, mol, sr_cols.tolist(), anchor_idx).to(dev)
            m = train(ctx, m, ctx.feats, tr, va, AsymmetricLoss().to(dev), a.epochs)
            P = T.predict(ctx, m, ctx.feats, te)
            rows += T.evaluate_rows(ctx, "phase5_5m", mn, "rescue", es, sid, "label_blind_random", s, P, prep)
            srm = [x["metric_value"] for x in rows if x["model_name"] == mn and x["split_id"] == sid
                   and x["subset"] == "serious_rare" and x["metric_name"] == "macro_ap"]
            print(f"  {sid} {mn} sr_macro={srm} ({time.time()-t0:.0f}s)", flush=True)
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows += T.baseline_rows(ctx, "phase5_5m", es, sid, "label_blind_random", s, prep)
    df = pd.DataFrame(rows); df["smoke_only_not_for_claims"] = False
    T.validate(df)
    out = OUT / ("molecular_rescue_results.csv" if a.mode == "final" else "molecular_rescue_dev_results.csv")
    if out.exists():   # merge-append: replace rows for the same (model, split), keep the rest
        old = pd.read_csv(out)
        key = set(zip(df.model_name, df.split_id))
        old = old[~old.apply(lambda r: (r.model_name, r.split_id) in key, axis=1)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
