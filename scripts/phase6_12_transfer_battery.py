#!/usr/bin/env python
"""Phase 6.12 — transfer battery: isolate LEARNED transfer from raw structure across the rare end.

The honest test of common->rare transfer: with a MATCHED linear head, does the learned representation
carry more rare-signal info than RAW STRUCTURE (graph embedding)? Swept over predictors
{structure_only, learned_rep, degree, random} x frequency bands {common, mid, rare, serious_rare} x the
12 gate-passing strict-cold splits. Per band: macro-AP mean +/- bootstrap CI over splits, and the paired
delta rep-structure (transfer credit). rep ~ structure  => no learned transfer to credit; the signal is
raw QSAR. rep >> structure on the rare bands => genuine transfer.

NO retraining of the deep models; reuses the frozen full-data rep + graph emb + the existing split infra.
Out -> artifacts/research/phase6/transfer_battery.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # Ctx, band_vec, sev_serious  # noqa: E402
import phase5_8_probe as P8  # load_model  # noqa: E402

SC = ROOT / "artifacts" / "research" / "strict_cold_split"
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "phase6"
BANDS = ["common", "mid", "rare", "serious_rare"]


def pair_feats(D, i1, i2):
    a, b = D[i1], D[i2]
    return np.concatenate([a, b, np.abs(a - b), a * b], 1).astype(np.float32)


def train_head(X, Ysub, dev, rng, epochs=18, lr=0.05, bs=16384):
    """matched linear multi-label head, BCE with per-label pos_weight, mini-batch on GPU (memory-safe)."""
    n, f = X.shape; L = Ysub.shape[1]
    Xt = torch.tensor(X, device=dev)
    pos = np.asarray(Ysub.sum(0)).ravel()
    pw = torch.tensor(np.clip((n - pos) / np.clip(pos, 1, None), 1, 500), dtype=torch.float32, device=dev)
    W = torch.zeros(f, L, device=dev, requires_grad=True)
    b = torch.zeros(L, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Ycsr = Ysub.tocsr(); idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, bs):
            bi = idx[s:s + bs]
            yb = torch.tensor(Ycsr[bi].toarray(), dtype=torch.float32, device=dev)
            opt.zero_grad(); loss = lossf(Xt[bi] @ W + b, yb); loss.backward(); opt.step()
    return W.detach(), b.detach()


def macro_ap(scores, Yd, bandmask, rankable, rng, cap=300):
    """macro-AP over a band; Yd is the DENSE subsampled test-label matrix; cap labels for speed."""
    cols = np.where(bandmask & rankable)[0]
    if len(cols) == 0:
        return None, 0
    if len(cols) > cap:
        cols = rng.choice(cols, cap, replace=False)
    aps = [average_precision_score(Yd[:, c], scores[:, c]) for c in cols]
    return float(np.mean(aps)), len(aps)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev)
    row_of = ctx.row_of                                   # rxnorm_id -> drug row used by feats/reps
    rng = np.random.default_rng(0)
    # learned rep (frozen full-data model) defines the row space N
    m, _ = P8.load_model(P8.CK / "rq5_asl_fulldata.pt")
    with torch.no_grad():
        REP = m.drug_reps({k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in ctx.feats.items()}).numpy()
    N = REP.shape[0]
    rs = REP.std(0) + 1e-6; REP = (REP - REP.mean(0)) / rs
    # structure-only drug vectors (graph embedding) aligned to the SAME rows
    gz = np.load(RQ5 / "rq5_drug_graph_emb.npz", allow_pickle=True)
    gids = {d: i for i, d in enumerate(gz["ids"].astype(str))} if "ids" in gz.files else None
    emb = gz[[k for k in gz.files if k != "ids"][0]]
    STRUCT = np.zeros((N, emb.shape[1]), np.float32)
    for d, j in (gids.items() if gids else []):
        r = row_of.get(d)
        if r is not None and 0 <= r < N:
            STRUCT[r] = emb[j]
    sd = STRUCT.std(0) + 1e-6; STRUCT = (STRUCT - STRUCT.mean(0)) / sd
    # degree (popularity) aligned to the same rows
    degmap = dict(zip(ctx.drugs.rxnorm_id, np.log1p(ctx.drugs["n_pair_rows"].fillna(0).to_numpy())))
    DEGV = np.zeros((N, 1), np.float32)
    for d, r in row_of.items():
        if 0 <= r < N:
            DEGV[r, 0] = degmap.get(d, 0.0)
    RAND = rng.standard_normal((N, 16)).astype(np.float32)

    cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv")
    gate = cand[cand.GATE_pass == True]  # noqa: E712
    d1 = ctx.pairs.ID1.map(row_of).fillna(0).astype(int).to_numpy()
    d2 = ctx.pairs.ID2.map(row_of).fillna(0).astype(int).to_numpy()
    preds = {"structure_only": STRUCT, "learned_rep": REP, "degree": DEGV, "random": RAND}
    partial = OUT / "transfer_battery_partial.json"
    per_split = json.loads(partial.read_text()) if partial.exists() else {p: {bd: [] for bd in BANDS} for p in preds}
    done = len(per_split["structure_only"]["common"])      # resume: skip already-completed splits
    print(f"resuming with {done} splits already done", flush=True)

    for gi, r in enumerate(gate.itertuples()):
        if gi < done:
            continue
        try:
            spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
            part = ctx.partition(spec); tr, va, te = ctx.pair_rows(part)
            if len(te) < 200:
                continue
            tf_full = np.asarray(ctx.Y[tr].sum(0)).ravel()
            cols = np.where(tf_full >= 1)[0]                   # labels with >=1 train positive
            tf = tf_full[cols]
            band = T.band_vec(tf); serious = ctx.sev_serious[cols]
            bmask = {"common": band == "common", "mid": band == "mid", "rare": band == "rare",
                     "serious_rare": (np.isin(band, ["rare", "extreme"])) & serious}
            Ytr = ctx.Y[tr][:, cols]
            te_eval = te if len(te) <= 15000 else rng.choice(te, 15000, replace=False)
            Yd = ctx.Y[te_eval][:, cols].toarray().astype(np.int8)   # dense subsampled test labels
            rankable = Yd.sum(0) > 0
            for pname, D in preds.items():
                Xtr = pair_feats(D, d1[tr], d2[tr]); Xte = pair_feats(D, d1[te_eval], d2[te_eval])
                W, b = train_head(Xtr, Ytr, dev, rng)
                sc = (torch.tensor(Xte, device=dev) @ W + b).cpu().numpy()
                for bd in BANDS:
                    ap, ncol = macro_ap(sc, Yd, bmask[bd], rankable, rng)
                    if ap is not None:
                        per_split[pname][bd].append(ap)
                del Xtr, Xte, W, b, sc
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  done split {r.ratio}|{r.mode}|s{r.seed}", flush=True)
        except Exception as e:
            print(f"  FAILED split {r.ratio}|{r.mode}|s{r.seed}: {type(e).__name__}: {e}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        (OUT / "transfer_battery_partial.json").write_text(json.dumps(per_split, indent=1))

    def ci(v):
        v = np.array(v)
        if len(v) < 2:
            return None
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(2000)]
        return [round(float(np.mean(v)), 6), round(float(np.percentile(bs, 2.5)), 6), round(float(np.percentile(bs, 97.5)), 6)]

    out = {"_provenance": {"date": "2026-06-29", "design": "matched linear head; structure(graph-emb) vs learned rep; 12 splits"},
           "bands": {}}
    for bd in BANDS:
        row = {p: ci(per_split[p][bd]) for p in preds}
        sv, st = np.array(per_split["learned_rep"][bd]), np.array(per_split["structure_only"][bd])
        if len(sv) == len(st) and len(sv) >= 2:
            d = sv - st; bs = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(2000)]
            row["DELTA_rep_minus_structure"] = [round(float(d.mean()), 6), round(float(np.percentile(bs, 2.5)), 6),
                                                round(float(np.percentile(bs, 97.5)), 6),
                                                "excludes_0" if (np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0) else "includes_0"]
        out["bands"][bd] = row
    (OUT / "transfer_battery.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
