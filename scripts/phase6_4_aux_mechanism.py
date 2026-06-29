#!/usr/bin/env python
"""Phase 6.4 — auxiliary MECHANISM supervision (transfer KNOWLEDGE, not labels).

Train the multimodal model to ALSO predict CYP inhibition (TDC Veith) as an auxiliary task on the drug
representation, alongside the main side-effect ASL loss. This forces the learned representation to
ENCODE mechanism (not just structure). Then ask: does mechanism-supervised training improve serious-
rare on STRICT drug-disjoint cold vs plain ASL (lambda=0)?  Paired over splits.

This is genuinely different from prior tests (mechanism as passive features / label-pooling): here the
model LEARNS the mechanism. Out -> artifacts/research/phase6/aux_mechanism.json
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
import phase3_5_build_strict_cold_split as B  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402
from src.ddi_risk_explorer.research.losses import AsymmetricLoss  # noqa: E402

TDC = ROOT / "data" / "external" / "tdc_cyp"
ISO = ["1A2", "2C9", "2C19", "2D6", "3A4"]
OUT = ROOT / "artifacts" / "research" / "phase6"


def ikey(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        return None


def build_cyp_targets(ctx):
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    ids = list(ctx.id_vocab)
    dik = {d: ikey(smap[d]) for d in ids if isinstance(smap.get(d), str)}
    n = ctx.n_drugs
    cyp = np.zeros((n, 5), np.float32); mask = np.zeros((n, 5), np.float32)
    for j, iso in enumerate(ISO):
        t = pd.read_csv(TDC / f"CYP{iso}_Veith.csv"); t["ik"] = t["Drug"].map(ikey)
        lab = t.dropna(subset=["ik"]).groupby("ik")["Y"].mean().round().astype(int)
        for d, row in ctx.row_of.items() if False else [(d, ctx.row_of[d]) for d in ids]:
            ik = dik.get(d)
            if ik is not None and ik in lab.index:
                cyp[row, j] = float(lab[ik]); mask[row, j] = 1.0
    return torch.tensor(cyp, device=ctx.device), torch.tensor(mask, device=ctx.device)


def train_aux(ctx, model, aux, feats, tr, va, Yt, cyp, cmask, lam, epochs=22, patience=5):
    opt = torch.optim.AdamW(list(model.parameters()) + list(aux.parameters()), lr=1e-3, weight_decay=1e-5)
    asl = AsymmetricLoss().to(ctx.device); BS = 4096
    best, bad, bs = 1e9, 0, None

    def ep(idx, tn):
        model.train(tn); aux.train(tn)
        order = np.random.permutation(idx) if tn else idx; tot = 0.0
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; jt = torch.tensor(j, device=ctx.device)
            reps = model.drug_reps(feats)
            r1, r2 = reps[ctx.d1[jt]], reps[ctx.d2[jt]]
            logit = model.head(torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], -1))
            yb = torch.tensor(Yt[j].toarray(), dtype=torch.float32, device=ctx.device)
            loss = asl(logit, yb)
            if lam > 0:
                al = aux(reps)
                ab = F.binary_cross_entropy_with_logits(al, cyp, reduction="none")
                loss = loss + lam * (ab * cmask).sum() / cmask.sum().clamp(min=1)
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
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); cyp, cmask = build_cyp_targets(ctx)
    print(f"CYP aux labels: {int((cmask.sum(1) > 0).sum())} drugs labeled", flush=True)
    splits = [("REFERENCE", "label_blind_random", 123)] + \
             [("A_70_15_15", "label_blind_random", s) for s in (42, 456)]
    rows = []; t0 = time.time()
    for ratio, mode, seed in splits:
        spec = {"ratio": ratio, "mode": mode, "seed": seed}
        part = ctx.partition(spec) if ratio == "REFERENCE" else B.partition_drugs(ctx.drugs, mode, B.RATIOS[ratio], seed)
        tr, va, te = ctx.pair_rows(part); prep = T.prep_split(ctx, tr, va, te)
        sid = f"{ratio}|{mode}|s{seed}"
        for lam in (0.0, 1.0):
            torch.manual_seed(42); np.random.seed(42)
            model = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels).to(dev)
            aux = nn.Linear(128, 5).to(dev)
            model = train_aux(ctx, model, aux, ctx.feats, tr, va, ctx.Y, cyp, cmask, lam)
            P = T.predict(ctx, model, ctx.feats, te)
            def macro(view):
                cols = np.where(prep["views"][view])[0]
                from sklearn.metrics import average_precision_score
                aps = [average_precision_score(prep["Yte"][:, c], P[:, c]) for c in cols if prep["Yte"][:, c].any()]
                return float(np.mean(aps)) if aps else 0.0
            rows.append({"split": sid, "lambda": lam, "serious_rare": round(macro("serious_rare"), 5),
                         "common": round(macro("common"), 5), "overall": round(macro("overall"), 5)})
            print(f"  {sid} lam={lam}: sr={rows[-1]['serious_rare']} common={rows[-1]['common']} ({time.time()-t0:.0f}s)", flush=True)
            del model, aux
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="split", columns="lambda", values="serious_rare")
    delta = (piv[1.0] - piv[0.0])
    summary = {"per_run": rows,
               "serious_rare_mean_lambda0": round(float(piv[0.0].mean()), 5),
               "serious_rare_mean_lambda1": round(float(piv[1.0].mean()), 5),
               "serious_rare_mean_delta_aux_minus_plain": round(float(delta.mean()), 5),
               "n_splits": len(piv), "per_split_delta": {k: round(float(v), 5) for k, v in delta.items()}}
    (OUT / "aux_mechanism.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
