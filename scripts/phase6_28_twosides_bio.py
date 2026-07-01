#!/usr/bin/env python
"""Phase 6.28 — does biology help on the REAL TWOSIDES observed outcome? (not DrugBank's rule-generated types)

On DrugBank, biology was redundant with structure (chemistry determines the rule-generated types). The
TWOSIDES observed side-effect signal is NOT rule-generated from structure, so biology might add there.
Strict drug-disjoint cold, 12 gate splits, serious-rare band. Frozen-feature MLP head:
  structure          : graph embedding pair
  structure+bio      : + Reactome pathway profile + STRING PPI-proximity
  structure+shuffled : biology shuffled across drugs (specificity control)
Paired DELTA over 12 splits. Out -> .../twosides_bio.json
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_strict_train as T  # noqa: E402
from phase6_12_transfer_battery import pair_feats, train_head, macro_ap  # noqa: E402

SC = ROOT / "artifacts" / "research" / "strict_cold_split"
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "phase6"
TOPK = 200


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = T.Ctx(dev); row_of = ctx.row_of; rng = np.random.default_rng(0)
    N = ctx.n_drugs
    # structure = graph embedding aligned to rows
    gz = np.load(RQ5 / "rq5_drug_graph_emb.npz", allow_pickle=True)
    gids = {d: i for i, d in enumerate(gz["ids"].astype(str))} if "ids" in gz.files else None
    emb = gz[[k for k in gz.files if k != "ids"][0]]
    STRUCT = np.zeros((N, emb.shape[1]), np.float32)
    for d, j in (gids.items() if gids else []):
        r = row_of.get(d)
        if r is not None and 0 <= r < N:
            STRUCT[r] = emb[j]
    STRUCT = (STRUCT - STRUCT.mean(0)) / (STRUCT.std(0) + 1e-6)
    # biology: pathway profile (top-K) + PPI targets
    rx2p = {k: set(v) for k, v in json.load(open(ROOT / "data/external/reactome/our_drug_pathways.json")).items()}
    rx2g = {k: set(v) for k, v in json.load(open(ROOT / "data/external/string/our_drug_targets.json")).items()}
    adj = {g: set(v) for g, v in json.load(open(ROOT / "data/external/string/gene_adj.json")).items()}
    freq = Counter(p for s in rx2p.values() for p in s); top = [p for p, _ in freq.most_common(TOPK)]; tj = {p: j for j, p in enumerate(top)}
    PROF = np.zeros((N, TOPK), np.float32); TGsets = [set() for _ in range(N)]
    for rx, ps in rx2p.items():
        r = row_of.get(rx)
        if r is not None and r < N:
            for p in ps:
                if p in tj:
                    PROF[r, tj[p]] = 1.0
    for rx, gs in rx2g.items():
        r = row_of.get(rx)
        if r is not None and r < N:
            TGsets[r] = gs
    EMPTY = frozenset()

    cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv"); gate = cand[cand.GATE_pass == True]  # noqa: E712
    d1 = ctx.pairs.ID1.map(row_of).fillna(0).astype(int).to_numpy(); d2 = ctx.pairs.ID2.map(row_of).fillna(0).astype(int).to_numpy()

    def ppi_pair(a, b):
        out = np.zeros((len(a), 3), np.float32)
        for k, (i, j) in enumerate(zip(a, b)):
            Ta, Tb = TGsets[i], TGsets[j]; cross = sum(len(adj.get(g, EMPTY) & Tb) for g in Ta)
            out[k] = [np.log1p(cross), len(Ta & Tb), cross / max(1, len(Ta) * len(Tb) + 1e-9)]
        return out

    res = {"structure": [], "bio": [], "shuffled": [], "d_bio": [], "d_vs_shuf": []}
    for r in gate.itertuples():
        try:
            spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
            part = ctx.partition(spec); tr, va, te = ctx.pair_rows(part)
            if len(te) < 200:
                continue
            sh = rng.permutation(N); PROFsh = PROF[sh]; TGsh = [TGsets[k] for k in sh]
            tf = np.asarray(ctx.Y[tr].sum(0)).ravel(); cols = np.where(tf >= 1)[0]
            band = T.band_vec(tf[cols]); serious = ctx.sev_serious[cols]
            bmask = {"serious_rare": np.isin(band, ["rare", "extreme"]) & serious}
            Ytr = ctx.Y[tr][:, cols]
            te_eval = te if len(te) <= 15000 else rng.choice(te, 15000, replace=False)
            Yd = ctx.Y[te_eval][:, cols].toarray().astype(np.int8); rankable = Yd.sum(0) > 0

            Str, Ste = pair_feats(STRUCT, d1[tr], d2[tr]), pair_feats(STRUCT, d1[te_eval], d2[te_eval])
            Btr = np.concatenate([Str, pair_feats(PROF, d1[tr], d2[tr]), ppi_pair(d1[tr], d2[tr])], 1)
            Bte = np.concatenate([Ste, pair_feats(PROF, d1[te_eval], d2[te_eval]), ppi_pair(d1[te_eval], d2[te_eval])], 1)
            Htr = np.concatenate([Str, pair_feats(PROFsh, d1[tr], d2[tr]), ppi_pair(d1[tr], d2[tr])], 1)  # ppi uses TGsets; shuffle below
            Hte = np.concatenate([Ste, pair_feats(PROFsh, d1[te_eval], d2[te_eval]), ppi_pair(d1[te_eval], d2[te_eval])], 1)

            def ap(X, Xte):
                W, b = train_head(X, Ytr, dev, rng)
                sc = (torch.tensor(Xte, device=dev) @ W + b).cpu().numpy()
                a, _ = macro_ap(sc, Yd, bmask["serious_rare"], rankable, rng); return a
            a_s, a_b, a_h = ap(Str, Ste), ap(Btr, Bte), ap(Htr, Hte)
            if None in (a_s, a_b, a_h):
                continue
            res["structure"].append(a_s); res["bio"].append(a_b); res["shuffled"].append(a_h)
            res["d_bio"].append(a_b - a_s); res["d_vs_shuf"].append(a_b - a_h)
            print(f"  {r.ratio}|{r.mode}|s{r.seed}: structure={a_s:.5f} +bio={a_b:.5f} +shuf={a_h:.5f} | bio-struct={a_b-a_s:+.5f}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  FAILED {r.ratio}|{r.mode}|s{r.seed}: {type(e).__name__}: {e}", flush=True)

    def ci(v):
        v = np.array(v)
        if len(v) < 2:
            return None
        bs = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(5000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return {"mean": round(float(v.mean()), 6), "ci": [round(lo, 6), round(hi, 6)], "n": len(v),
                "verdict": "excludes_0" if (lo > 0 or hi < 0) else "includes_0"}
    out = {"_provenance": {"date": "2026-07-01", "test": "biology on TWOSIDES serious-rare, 12 splits"},
           "serious_rare_AP": {k: ci(res[k]) for k in ["structure", "bio", "shuffled"]},
           "DELTA_bio_over_structure": ci(res["d_bio"]),
           "DELTA_bio_vs_shuffled": ci(res["d_vs_shuf"])}
    (OUT / "twosides_bio.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
