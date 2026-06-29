#!/usr/bin/env python
"""Phase 6.6 — auxiliary TARGET (PD) supervision, validated like 6.5.

Same idea as 6.4/6.5 but the auxiliary task is predicting drug->TARGET membership (DGIdb, 60 genes,
1218 drugs matched — broad PD+PK coverage) instead of just CYP. Arms per split: plain | target_aux |
random_aux (shuffled). 12 strict splits, paired CI + mechanism-specificity control.
Out -> artifacts/research/phase6/target_aux_validation.json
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
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
import phase3_5_build_strict_cold_split as B  # noqa: E402
import phase6_4_aux_mechanism as A4  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "phase6"


def build_targets(ctx):
    z = np.load(ROOT / "data/external/dgidb/drug_target_top.npz", allow_pickle=True)
    ids = list(z["ids"]); M = z["matrix"].astype(np.float32); mk = z["mask"].astype(np.float32)
    # align to ctx.id_vocab order
    row = {d: i for i, d in enumerate(ids)}
    n = ctx.n_drugs; k = M.shape[1]
    T_ = np.zeros((n, k), np.float32); MK = np.zeros((n, k), np.float32)
    for d, r in ctx.row_of.items():
        if d in row:
            T_[r] = M[row[d]]; MK[r] = mk[row[d]]
    return torch.tensor(T_, device=ctx.device), torch.tensor(MK, device=ctx.device), k


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); tgt, mask, K = build_targets(ctx)
    tn = tgt.cpu().numpy(); mn = mask.cpu().numpy()
    lab = np.where(mn.sum(1) > 0)[0]
    perm = np.random.default_rng(0).permutation(lab)
    tr_rand = tn.copy(); tr_rand[lab] = tn[perm]; tr_rand = torch.tensor(tr_rand, device=dev)
    print(f"target aux: {len(lab)} drugs, {K} genes", flush=True)
    gate = pd.read_csv(ROOT / "artifacts/research/strict_cold_split/strict_cold_candidate_splits.csv")
    gate = gate[gate.GATE_pass == True]  # noqa: E712
    arms = {"plain": (0.0, tgt), "target_aux": (1.0, tgt), "random_aux": (1.0, tr_rand)}
    rows = []; t0 = time.time()
    for r in gate.itertuples():
        part = B.partition_drugs(ctx.drugs, r.mode, B.RATIOS[r.ratio], int(r.seed))
        trp, va, te = ctx.pair_rows(part); prep = T.prep_split(ctx, trp, va, te)
        sid = f"{r.ratio}|{r.mode}|s{r.seed}"
        srcols = np.where(prep["views"]["serious_rare"])[0]; cmcols = np.where(prep["views"]["common"])[0]
        for arm, (lam, target) in arms.items():
            torch.manual_seed(42); np.random.seed(42)
            model = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels).to(dev)
            aux = nn.Linear(128, K).to(dev)
            model = A4.train_aux(ctx, model, aux, ctx.feats, trp, va, ctx.Y, target, mask, lam)
            P = T.predict(ctx, model, ctx.feats, te)
            sr = float(np.mean([average_precision_score(prep["Yte"][:, c], P[:, c]) for c in srcols if prep["Yte"][:, c].any()]))
            cm = float(np.mean([average_precision_score(prep["Yte"][:, c], P[:, c]) for c in cmcols if prep["Yte"][:, c].any()]))
            rows.append({"split": sid, "arm": arm, "serious_rare": round(sr, 6), "common": round(cm, 6)})
            print(f"  {sid} {arm}: sr={sr:.5f} cm={cm:.5f} ({time.time()-t0:.0f}s)", flush=True)
            del model, aux
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(OUT / "_target_aux_rows.csv", index=False)
    df = pd.DataFrame(rows)

    def paired(a, b, view="serious_rare"):
        pa = df[df.arm == a].set_index("split")[view]; pb = df[df.arm == b].set_index("split")[view]
        ids = pa.index.intersection(pb.index); d = (pa[ids] - pb[ids]).to_numpy()
        m = d.mean(); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        return {"mean_delta": round(float(m), 6), "ci95": [round(float(m - h), 6), round(float(m + h), 6)], "n": len(d),
                "verdict": "EXCLUDES_0_positive" if m - h > 0 else ("EXCLUDES_0_negative" if m + h < 0 else "INCLUDES_0_UNRESOLVED")}
    # split-type breakdown
    df["stype"] = df.split.str.contains("product_degree_stratified").map({True: "stratified", False: "random"})
    summary = {"n_splits": df.split.nunique(),
               "serious_rare": {"target_aux_minus_plain": paired("target_aux", "plain"),
                                "target_aux_minus_random_aux": paired("target_aux", "random_aux")},
               "by_split_type": {}}
    for st in ["random", "stratified"]:
        sub = df[df.stype == st]
        pa = sub[sub.arm == "target_aux"].set_index("split").serious_rare
        pb = sub[sub.arm == "plain"].set_index("split").serious_rare
        ids = pa.index.intersection(pb.index); d = (pa[ids] - pb[ids]).to_numpy()
        summary["by_split_type"][st] = {"target_aux_minus_plain_mean": round(float(d.mean()), 6), "n": len(d)}
    (OUT / "target_aux_validation.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
