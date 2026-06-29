#!/usr/bin/env python
"""Phase 6.7 — degree control: is the target-aux random-split gain MECHANISM or POPULARITY?

Adds a degree_aux arm: the auxiliary task predicts log-degree (a pure popularity signal) on the SAME
masked drugs as the target aux. If degree_aux reproduces target_aux's random-split serious-rare gain,
the gain is the degree/coverage confound, not mechanism. 12 strict splits. Out compared to the saved
target_aux / plain rows. -> artifacts/research/phase6/degree_control.json
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
import phase3_5_build_strict_cold_split as B  # noqa: E402
import phase6_6_target_aux as A6  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402
from src.ddi_risk_explorer.research.losses import AsymmetricLoss  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "phase6"


def train_degree(ctx, model, aux, feats, tr, va, Yt, deg, mask, epochs=22, patience=5):
    opt = torch.optim.AdamW(list(model.parameters()) + list(aux.parameters()), lr=1e-3, weight_decay=1e-5)
    asl = AsymmetricLoss().to(ctx.device); BS = 4096; best, bad, bs = 1e9, 0, None

    def ep(idx, tn):
        model.train(tn); aux.train(tn)
        order = np.random.permutation(idx) if tn else idx; tot = 0.0
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; jt = torch.tensor(j, device=ctx.device)
            reps = model.drug_reps(feats)
            r1, r2 = reps[ctx.d1[jt]], reps[ctx.d2[jt]]
            logit = model.head(torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], -1))
            yb = torch.tensor(Yt[j].toarray(), dtype=torch.float32, device=ctx.device)
            pred = aux(reps).squeeze(-1)
            auxl = ((pred - deg) ** 2 * mask).sum() / mask.sum().clamp(min=1)   # MSE on masked drugs
            loss = asl(logit, yb) + auxl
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
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev)
    _, mask, _ = A6.build_targets(ctx)
    dmask = (mask.sum(1) > 0).float()                              # same labeled-drug mask
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")
    deg = np.zeros(ctx.n_drugs, np.float32)
    for d, r in ctx.row_of.items():
        deg[r] = np.log1p(float(pu.loc[d, "n_pair_rows"])) if d in pu.index else 0.0
    deg = torch.tensor((deg - deg.mean()) / (deg.std() + 1e-6), device=dev)
    gate = pd.read_csv(ROOT / "artifacts/research/strict_cold_split/strict_cold_candidate_splits.csv")
    gate = gate[gate.GATE_pass == True]  # noqa: E712
    rows = []; t0 = time.time()
    for r in gate.itertuples():
        part = B.partition_drugs(ctx.drugs, r.mode, B.RATIOS[r.ratio], int(r.seed))
        trp, va, te = ctx.pair_rows(part); prep = T.prep_split(ctx, trp, va, te)
        sid = f"{r.ratio}|{r.mode}|s{r.seed}"
        srcols = np.where(prep["views"]["serious_rare"])[0]
        torch.manual_seed(42); np.random.seed(42)
        model = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels).to(dev)
        aux = nn.Linear(128, 1).to(dev)
        model = train_degree(ctx, model, aux, ctx.feats, trp, va, ctx.Y, deg, dmask)
        P = T.predict(ctx, model, ctx.feats, te)
        sr = float(np.mean([average_precision_score(prep["Yte"][:, c], P[:, c]) for c in srcols if prep["Yte"][:, c].any()]))
        rows.append({"split": sid, "arm": "degree_aux", "serious_rare": round(sr, 6)})
        print(f"  {sid} degree_aux: sr={sr:.5f} ({time.time()-t0:.0f}s)", flush=True)
        del model, aux
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    dg = pd.DataFrame(rows)
    tgt = pd.read_csv(OUT / "_target_aux_rows.csv")
    pl = tgt[tgt.arm == "plain"].set_index("split").serious_rare
    ta = tgt[tgt.arm == "target_aux"].set_index("split").serious_rare
    da = dg.set_index("split").serious_rare
    out = {"per_split": rows, "by_split_type": {}}
    dg["stype"] = dg.split.str.contains("product_degree_stratified").map({True: "strat", False: "random"})
    for st in ["random", "strat"]:
        ids = dg[dg.stype == st].split
        out["by_split_type"][st] = {
            "degree_aux_minus_plain": round(float((da[ids].values - pl[ids].values).mean()), 6),
            "target_aux_minus_plain": round(float((ta[ids].values - pl[ids].values).mean()), 6),
            "target_aux_minus_degree_aux": round(float((ta[ids].values - da[ids].values).mean()), 6)}
    (OUT / "degree_control.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["by_split_type"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
