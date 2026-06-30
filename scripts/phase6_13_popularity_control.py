#!/usr/bin/env python
"""Phase 6.13 — popularity-control tie-breaker: does the learned rep add ANYTHING beyond
structure + popularity on the rare end?

6.12 showed rep > structure on the rare bands, but degree (popularity) still scores ~0.06 on the
degree-stratified anchor -> the popularity confound is alive, and rep>structure is consistent with the
rep merely capturing a fraction of popularity. The discriminating test: build structure+degree and
rep+degree predictors and ask whether rep+degree beats structure+degree. degree is computed TRAIN-ONLY
(leak-free; each drug's pair count within the split's TRAIN pairs).

  DELTA = (rep+degree) - (structure+degree), paired bootstrap CI over splits, stratified vs random.
  excludes_0 positive  -> residual signal beyond structure+popularity (candidate transfer)
  includes_0           -> rep's rare-end edge was popularity capture (NO transfer)
Out -> artifacts/research/phase6/popularity_control.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
import phase5_8_probe as P8  # noqa: E402
from phase6_12_transfer_battery import pair_feats, train_head, macro_ap  # noqa: E402

SC = ROOT / "artifacts" / "research" / "strict_cold_split"
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "phase6"
EVAL_BANDS = ["rare", "serious_rare"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); row_of = ctx.row_of; rng = np.random.default_rng(0)
    m, _ = P8.load_model(P8.CK / "rq5_asl_fulldata.pt")
    with torch.no_grad():
        REP = m.drug_reps({k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in ctx.feats.items()}).numpy()
    N = REP.shape[0]; REP = (REP - REP.mean(0)) / (REP.std(0) + 1e-6)
    gz = np.load(RQ5 / "rq5_drug_graph_emb.npz", allow_pickle=True)
    gids = {d: i for i, d in enumerate(gz["ids"].astype(str))} if "ids" in gz.files else None
    emb = gz[[k for k in gz.files if k != "ids"][0]]
    STRUCT = np.zeros((N, emb.shape[1]), np.float32)
    for d, j in (gids.items() if gids else []):
        r = row_of.get(d)
        if r is not None and 0 <= r < N:
            STRUCT[r] = emb[j]
    STRUCT = (STRUCT - STRUCT.mean(0)) / (STRUCT.std(0) + 1e-6)

    cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv"); gate = cand[cand.GATE_pass == True]  # noqa: E712
    d1 = ctx.pairs.ID1.map(row_of).fillna(0).astype(int).to_numpy()
    d2 = ctx.pairs.ID2.map(row_of).fillna(0).astype(int).to_numpy()
    res = {bd: {"structure_plus_degree": [], "rep_plus_degree": [], "degree_trainonly": [],
                "mode": []} for bd in EVAL_BANDS}

    for r in gate.itertuples():
        try:
            spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
            part = ctx.partition(spec); tr, va, te = ctx.pair_rows(part)
            if len(te) < 200:
                continue
            # TRAIN-ONLY degree (leak-free)
            dtr = np.zeros(N, np.float64)
            np.add.at(dtr, d1[tr], 1.0); np.add.at(dtr, d2[tr], 1.0)
            DEG = np.log1p(dtr).reshape(-1, 1).astype(np.float32)
            DEG = (DEG - DEG.mean()) / (DEG.std() + 1e-6)
            SD = np.concatenate([STRUCT, DEG], 1); RD = np.concatenate([REP, DEG], 1)
            tf_full = np.asarray(ctx.Y[tr].sum(0)).ravel(); cols = np.where(tf_full >= 1)[0]
            tf = tf_full[cols]; band = T.band_vec(tf); serious = ctx.sev_serious[cols]
            bmask = {"rare": band == "rare", "serious_rare": np.isin(band, ["rare", "extreme"]) & serious}
            te_eval = te if len(te) <= 15000 else rng.choice(te, 15000, replace=False)
            Yd = ctx.Y[te_eval][:, cols].toarray().astype(np.int8); rankable = Yd.sum(0) > 0; Ytr = ctx.Y[tr][:, cols]
            scores = {}
            for pname, D in [("structure_plus_degree", SD), ("rep_plus_degree", RD), ("degree_trainonly", DEG)]:
                Xtr = pair_feats(D, d1[tr], d2[tr]); Xte = pair_feats(D, d1[te_eval], d2[te_eval])
                W, b = train_head(Xtr, Ytr, dev, rng)
                scores[pname] = (torch.tensor(Xte, device=dev) @ W + b).cpu().numpy(); del Xtr, Xte, W, b
            for bd in EVAL_BANDS:
                for pname in ("structure_plus_degree", "rep_plus_degree", "degree_trainonly"):
                    ap, _ = macro_ap(scores[pname], Yd, bmask[bd], rankable, rng)
                    res[bd][pname].append(ap if ap is not None else np.nan)
                res[bd]["mode"].append(r.mode)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  done {r.ratio}|{r.mode}|s{r.seed}", flush=True)
            (OUT / "popularity_control_partial.json").write_text(json.dumps(res, indent=1))
        except Exception as e:
            print(f"  FAILED {r.ratio}|{r.mode}|s{r.seed}: {type(e).__name__}: {e}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    def delta_ci(rd, sd, mask):
        rd, sd = np.array(rd), np.array(sd); d = (rd - sd)[mask]
        d = d[~np.isnan(d)]
        if len(d) < 2:
            return None
        bs = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(d.mean()), 6), "ci": [round(lo, 6), round(hi, 6)],
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0", "n": int(len(d))}

    out = {"_provenance": {"date": "2026-06-30", "test": "(rep+degree) - (structure+degree); train-only degree"},
           "bands": {}}
    for bd in EVAL_BANDS:
        mode = np.array(res[bd]["mode"])
        strat = mode == "product_degree_stratified"; rand = mode == "label_blind_random"
        out["bands"][bd] = {
            "means": {p: round(float(np.nanmean(res[bd][p])), 6) for p in ("structure_plus_degree", "rep_plus_degree", "degree_trainonly")},
            "DELTA_rep_vs_struct_given_degree": {
                "stratified_anchor": delta_ci(res[bd]["rep_plus_degree"], res[bd]["structure_plus_degree"], strat),
                "random": delta_ci(res[bd]["rep_plus_degree"], res[bd]["structure_plus_degree"], rand),
                "all": delta_ci(res[bd]["rep_plus_degree"], res[bd]["structure_plus_degree"], np.ones(len(mode), bool))}}
    (OUT / "popularity_control.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
