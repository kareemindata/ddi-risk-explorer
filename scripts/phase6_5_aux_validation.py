#!/usr/bin/env python
"""Phase 6.5 — validate the auxiliary-mechanism result: is it MECHANISM-specific (real) or just
multi-task regularization? + paired CI over 12 strict splits.

Arms per split: plain (lambda=0) | cyp_aux (real CYP labels) | random_aux (SHUFFLED CYP labels:
same task difficulty, no real structure->mechanism correspondence). Decisive control:
  cyp_aux - plain        > 0 (CI)  -> auxiliary mechanism helps serious-rare
  cyp_aux - random_aux   > 0 (CI)  -> the help is MECHANISM-SPECIFIC, not generic regularization
Out -> artifacts/research/phase6/aux_validation.json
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


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); cyp, cmask = A4.build_cyp_targets(ctx)
    # shuffled control: permute label-rows among LABELED drugs only (same mask, broken correspondence)
    cyp_np = cyp.cpu().numpy().copy(); mask_np = cmask.cpu().numpy()
    lab_rows = np.where(mask_np.sum(1) > 0)[0]
    perm = np.random.default_rng(0).permutation(lab_rows)
    cyp_rand = cyp_np.copy(); cyp_rand[lab_rows] = cyp_np[perm]
    cyp_rand = torch.tensor(cyp_rand, device=dev)
    print(f"CYP aux labels: {len(lab_rows)} drugs", flush=True)

    gate = pd.read_csv(ROOT / "artifacts/research/strict_cold_split/strict_cold_candidate_splits.csv")
    gate = gate[gate.GATE_pass == True]  # noqa: E712
    arms = {"plain": (0.0, cyp), "cyp_aux": (1.0, cyp), "random_aux": (1.0, cyp_rand)}
    rows = []; t0 = time.time()
    for r in gate.itertuples():
        spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
        part = B.partition_drugs(ctx.drugs, r.mode, B.RATIOS[r.ratio], int(r.seed))
        tr, va, te = ctx.pair_rows(part); prep = T.prep_split(ctx, tr, va, te)
        sid = f"{r.ratio}|{r.mode}|s{r.seed}"
        srcols = np.where(prep["views"]["serious_rare"])[0]
        cmcols = np.where(prep["views"]["common"])[0]
        for arm, (lam, target) in arms.items():
            torch.manual_seed(42); np.random.seed(42)
            model = MultiModalDrugModel(ctx.n_drugs, ctx.n_tokens, len(T.CATEGORIES), ctx.n_labels).to(dev)
            aux = nn.Linear(128, 5).to(dev)
            model = A4.train_aux(ctx, model, aux, ctx.feats, tr, va, ctx.Y, target, cmask, lam)
            P = T.predict(ctx, model, ctx.feats, te)
            sr = float(np.mean([average_precision_score(prep["Yte"][:, c], P[:, c]) for c in srcols if prep["Yte"][:, c].any()]))
            cm = float(np.mean([average_precision_score(prep["Yte"][:, c], P[:, c]) for c in cmcols if prep["Yte"][:, c].any()]))
            rows.append({"split": sid, "arm": arm, "serious_rare": round(sr, 6), "common": round(cm, 6)})
            print(f"  {sid} {arm}: sr={sr:.5f} cm={cm:.5f} ({time.time()-t0:.0f}s)", flush=True)
            del model, aux
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(OUT / "_aux_validation_rows.csv", index=False)

    df = pd.DataFrame(rows)

    def paired(a, b, view="serious_rare"):
        pa = df[df.arm == a].set_index("split")[view]; pb = df[df.arm == b].set_index("split")[view]
        ids = pa.index.intersection(pb.index); d = (pa[ids] - pb[ids]).to_numpy()
        m = d.mean(); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        return {"mean_delta": round(float(m), 6), "ci95": [round(float(m - h), 6), round(float(m + h), 6)],
                "n": len(d), "verdict": "EXCLUDES_0_positive" if m - h > 0 else
                ("EXCLUDES_0_negative" if m + h < 0 else "INCLUDES_0_UNRESOLVED")}
    summary = {"n_splits": df.split.nunique(),
               "serious_rare": {"cyp_aux_minus_plain": paired("cyp_aux", "plain"),
                                "cyp_aux_minus_random_aux (MECHANISM-SPECIFICITY)": paired("cyp_aux", "random_aux"),
                                "random_aux_minus_plain (pure regularization)": paired("random_aux", "plain")},
               "common": {"cyp_aux_minus_plain": paired("cyp_aux", "plain", "common"),
                          "cyp_aux_minus_random_aux": paired("cyp_aux", "random_aux", "common")},
               "means": df.groupby("arm")[["serious_rare", "common"]].mean().round(6).to_dict()}
    (OUT / "aux_validation.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
