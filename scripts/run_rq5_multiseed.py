#!/usr/bin/env python
"""Multi-seed confidence intervals: Stage 2 ASL single-head vs Stage 3B transfer.

FIXED cold-drug split + fixed data artifacts + fixed label bands + fixed eval
protocol. Only the TRAINING/INIT seed varies (torch/np). Determines whether the
single-seed tradeoff (ASL led serious-rare/rare; 3B led aggregate) is robust or
seed-sensitive. NO architecture change, NO new experiment.

Unified eval protocol (applied IDENTICALLY to both models): per-label AP computed
once; bands taken from the FIXED train-frequency band index; "absent" kept as its
own band (NOT remapped to extreme) so untrainable zero-train-positive labels do
not dilute the tail; serious-rare = severity in {serious,severe,fatal} AND band in
{rare,extreme}. micro_ap is the only extra full-flatten pass.

Outputs:
  rq5_multiseed_raw.json              per-seed metrics for both models
  rq5_multiseed_sanity.json           run-level sanity (losses/probs/split/bands)
  rq5_multiseed_summary.csv           Table 1: mean +- 95% CI per metric
  rq5_multiseed_pairwise.csv          Table 2: paired (3B - ASL) diff + CI + winner
  rq5_multiseed_stability.csv         Table 3: per-model per-metric mean/std/min/max
  rq5_multiseed_serious_rare.csv      Table 5: serious-rare seed-by-seed + winner
  rq5_multiseed_manifest.json/.csv    run manifest / config table (protocol+hparams)
  rq5_multiseed_perlabel_ap_{m}_{s}.csv  per-seed per-label AP (sanity: no missing)

Run: python scripts/run_rq5_multiseed.py --seeds 42 123 456 789 1000
"""
from __future__ import annotations
import argparse, json, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research import losses as L, metrics as M  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    MultiModalDrugModel, StratifiedMultiModalModel, build_drug_feature_tensors)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_multiseed")
RQ5 = ROOT / "artifacts" / "research" / "rq5"
CATS = ["small_molecule", "small_molecule_unmapped", "inorganic", "biologic",
        "vaccine", "combination", "other_nongraph"]
BATCH, TOPK = 4096, 15
BANDS = ["common", "mid", "rare", "extreme"]
METRICS = ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap",
           "micro_ap", "recall_at_k", "precision_at_k"]


def evaluate(prob, Yte, band_index):
    """Return (metrics dict, per-label ap array, prob-stats dict).
    prob/Yte are (N, L) in COLUMN order; band_index sorted by col."""
    from sklearn.metrics import average_precision_score
    bands = band_index["band"].to_numpy()
    sev = band_index["severity"].to_numpy()
    ap = M.per_label_metrics(Yte, prob)["ap"]              # (L,) computed once

    def band_ap(b):
        m = bands == b
        return float(np.nanmean(ap[m])) if m.any() and not np.isnan(ap[m]).all() else float("nan")

    sr = np.array([(s in ("serious", "severe", "fatal")) and (b in ("rare", "extreme"))
                   for s, b in zip(sev, bands)])
    sr_ap = float(np.nanmean(ap[sr])) if sr.any() and not np.isnan(ap[sr]).all() else float("nan")
    macro_ap = float(np.nanmean(ap))
    yt, ys = Yte.ravel(), prob.ravel()
    micro_ap = float(average_precision_score(yt, ys)) if yt.sum() not in (0, len(yt)) else float("nan")
    prk = M.precision_recall_at_k(Yte, prob, k=TOPK)
    pstats = {"prob_min": float(np.min(prob)), "prob_max": float(np.max(prob)),
              "prob_mean": float(np.mean(prob)), "prob_std": float(np.std(prob)),
              "prob_nonfinite": int((~np.isfinite(prob)).sum()),
              "test_pos_count": int(yt.sum()), "test_pos_rate": float(yt.mean()),
              "n_labels_scored": int((~np.isnan(ap)).sum()),
              "n_labels_total": int(ap.shape[0])}
    metrics = {"common": band_ap("common"), "mid": band_ap("mid"), "rare": band_ap("rare"),
               "extreme": band_ap("extreme"), "serious_rare_ap": sr_ap, "macro_ap": macro_ap,
               "micro_ap": micro_ap, "recall_at_k": prk["recall_at_k"],
               "precision_at_k": prk["precision_at_k"]}
    return metrics, ap, pstats


def make_batches(idx, shuffle):
    o = np.random.permutation(idx) if shuffle else idx
    for i in range(0, len(o), BATCH):
        yield o[i:i + BATCH]


def _explosion(losses):
    """A loss is 'exploded' if any value is non-finite OR jumps >50x the first."""
    fin = [x for x in losses if math.isfinite(x)]
    nonfinite = len(losses) - len(fin)
    base = fin[0] if fin else float("nan")
    mx = max(fin) if fin else float("nan")
    exploded = bool(nonfinite) or (math.isfinite(base) and base > 0 and mx > 50 * base)
    return {"n_nonfinite": nonfinite, "first": round(base, 5) if math.isfinite(base) else None,
            "max": round(mx, 5) if math.isfinite(mx) else None, "exploded": exploded}


def train_eval_asl(seed, feats, d1, d2, Y, tr, va, te, band_index, n_drugs, n_tokens, device):
    torch.manual_seed(seed); np.random.seed(seed)
    n_labels = Y.shape[1]
    model = MultiModalDrugModel(n_drugs, n_tokens, len(CATS), n_labels,
                                use_graph=True, use_id=True, use_name=True, use_cat=True).to(device)
    crit = L.AsymmetricLoss(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    tr_losses = []

    def run(idx, train):
        model.train() if train else model.eval()
        tot, nb = 0.0, 0
        for j in make_batches(idx, train):
            jt = torch.tensor(j, device=device)
            logit = model(feats, d1[jt], d2[jt])
            if train:
                yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
                loss = crit(logit, yb); opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1
        return tot / max(nb, 1)

    best, bs, bad, vbest = float("inf"), None, 0, float("inf")
    for ep in range(40):
        tl = run(tr, True); tr_losses.append(tl)
        with torch.no_grad():
            vl = 0.0; nb = 0
            for j in make_batches(va, False):
                jt = torch.tensor(j, device=device)
                yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
                vl += float(crit(model(feats, d1[jt], d2[jt]), yb)); nb += 1
            vl /= max(nb, 1)
        if vl < best - 1e-5:
            best, bs, bad, vbest = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0, vl
        else:
            bad += 1
            if bad >= 5:
                break
    if bs:
        model.load_state_dict(bs)
    model.eval(); probs = []
    with torch.no_grad():
        for j in make_batches(te, False):
            jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy())
    met, ap, pstats = evaluate(np.concatenate(probs), Y[te].toarray().astype(np.float32), band_index)
    diag = {"epochs_run": len(tr_losses), "val_loss_best": round(vbest, 5),
            "loss": _explosion(tr_losses), **pstats}
    return met, ap, diag


def train_eval_3b(seed, feats, d1, d2, Y, tr, va, te, band_index, band_cols, n_drugs, n_tokens, device):
    torch.manual_seed(seed); np.random.seed(seed)
    model = StratifiedMultiModalModel(n_drugs, n_tokens, len(CATS), band_cols, Y.shape[1]).to(device)
    crit = L.AsymmetricLoss(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    tr_losses = []

    def run(idx, train):
        model.train() if train else model.eval()
        tot, nb = 0.0, 0
        for j in make_batches(idx, train):
            jt = torch.tensor(j, device=device)
            bl = model.forward_bands(feats, d1[jt], d2[jt]); loss = 0.0
            for band, logit in bl.items():
                yb = torch.tensor(Y[j][:, band_cols[band]].toarray(), dtype=torch.float32, device=device)
                loss = loss + crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        return tot / max(nb, 1)

    def phase(maxep, pat, collect):
        best, bs, bad, vbest = float("inf"), None, 0, float("inf")
        for ep in range(maxep):
            tl = run(tr, True); collect.append(tl)
            with torch.no_grad():
                vl = run(va, False)
            if vl < best - 1e-5:
                best, bs, bad, vbest = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0, vl
            else:
                bad += 1
                if bad >= pat:
                    break
        if bs:
            model.load_state_dict(bs)
        return len(collect), vbest

    p1n, _ = phase(15, 4, tr_losses)
    for b in ["mid", "rare", "extreme"]:
        model.warm_start_band("common", b)
    total_n, vbest = phase(30, 5, tr_losses)
    p2n = total_n - p1n
    model.eval(); probs = []
    with torch.no_grad():
        for j in make_batches(te, False):
            jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy())
    met, ap, pstats = evaluate(np.concatenate(probs), Y[te].toarray().astype(np.float32), band_index)
    diag = {"p1_epochs": p1n, "p2_epochs": p2n, "val_loss_best": round(vbest, 5),
            "loss": _explosion(tr_losses), **pstats}
    return met, ap, diag


def ci(vals, alpha=0.05):
    vals = np.array([v for v in vals if v is not None and not np.isnan(v)], float)
    n = len(vals)
    if n < 2:
        return float(vals[0]) if n else float("nan"), float("nan")
    m, sd = float(vals.mean()), float(vals.std(ddof=1))
    h = stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
    return m, h


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1000])
    args = p.parse_args()
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str, "pair_id": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str}); id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", RQ5 / "rq5_drug_graph_emb.npz", CATS, device)
    split = pairs["split"].to_numpy()
    train_rows = np.where(split == "train")[0]
    tfreq = np.asarray(Y[train_rows].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)   # COLUMN order
    band_index["train_freq"] = tfreq[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]
    band_cols = {b: [] for b in BANDS}                 # MODEL head routing: absent->extreme
    for _, r in band_index.iterrows():
        b = r["band"] if r["band"] != "absent" else "extreme"; band_cols[b].append(int(r["col"]))
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]; te = np.where(split == "test")[0]
    n_drugs = len(id_vocab)

    # FIXED reference fingerprint (must be seed-invariant — drift sentinel).
    eval_band_counts = band_index["band"].value_counts().to_dict()
    fixed = {"n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
             "n_labels": int(Y.shape[1]), "split_sig": str(pairs["split"].value_counts().to_dict()),
             "eval_band_counts": {k: int(v) for k, v in eval_band_counts.items()},
             "model_head_band_counts": {k: len(v) for k, v in band_cols.items()},
             "train_pos_total": int(tfreq.sum())}

    raw = {"ASL_single_head": {}, "3B_transfer": {}}
    diags = {"ASL_single_head": {}, "3B_transfer": {}}
    bi = band_index[["meddra_id", "name", "band", "severity", "train_freq"]].reset_index(drop=True)
    t0 = time.time()
    for s in args.seeds:
        log.info("=== seed %d : ASL single-head ===", s)
        m_a, ap_a, dg_a = train_eval_asl(s, feats, d1, d2, Y, tr, va, te, band_index, n_drugs, n_tokens, device)
        raw["ASL_single_head"][s] = m_a; diags["ASL_single_head"][s] = dg_a
        bi.assign(ap=ap_a).to_csv(RQ5 / f"rq5_multiseed_perlabel_ap_ASL_{s}.csv", index=False)
        log.info("  ASL s=%d serious_rare=%.4f rare=%.4f macro=%.4f micro=%.4f | loss_exploded=%s prob[%.3f,%.3f]",
                 s, m_a["serious_rare_ap"], m_a["rare"], m_a["macro_ap"], m_a["micro_ap"],
                 dg_a["loss"]["exploded"], dg_a["prob_min"], dg_a["prob_max"])
        log.info("=== seed %d : 3B transfer ===", s)
        m_b, ap_b, dg_b = train_eval_3b(s, feats, d1, d2, Y, tr, va, te, band_index, band_cols, n_drugs, n_tokens, device)
        raw["3B_transfer"][s] = m_b; diags["3B_transfer"][s] = dg_b
        bi.assign(ap=ap_b).to_csv(RQ5 / f"rq5_multiseed_perlabel_ap_3B_{s}.csv", index=False)
        log.info("  3B  s=%d serious_rare=%.4f rare=%.4f macro=%.4f micro=%.4f | loss_exploded=%s prob[%.3f,%.3f]",
                 s, m_b["serious_rare_ap"], m_b["rare"], m_b["macro_ap"], m_b["micro_ap"],
                 dg_b["loss"]["exploded"], dg_b["prob_min"], dg_b["prob_max"])
    (RQ5 / "rq5_multiseed_raw.json").write_text(json.dumps(raw, indent=2, default=str))

    # ---------- Run-level sanity ----------
    sanity = {"fixed_reference": fixed, "seeds": list(args.seeds), "per_seed": {}, "flags": []}
    for model in raw:
        for s in args.seeds:
            d = diags[model][s]
            tag = f"{model}/seed{s}"
            sanity["per_seed"][tag] = d
            if d["loss"]["exploded"]:
                sanity["flags"].append(f"{tag}: LOSS EXPLOSION ({d['loss']})")
            if d["prob_nonfinite"]:
                sanity["flags"].append(f"{tag}: {d['prob_nonfinite']} non-finite probs")
            if d["prob_std"] < 1e-6:
                sanity["flags"].append(f"{tag}: DEGENERATE probs (std~0, all-equal output)")
            if not (0 < d["test_pos_rate"] < 1):
                sanity["flags"].append(f"{tag}: degenerate test labels (all-pos/all-neg)")
            for k in ("macro_ap", "micro_ap"):
                if raw[model][s][k] is not None and not np.isfinite(raw[model][s][k]):
                    sanity["flags"].append(f"{tag}: non-finite {k}")
    # split / band / test-positive drift across seeds (must be identical -> data fixed)
    tp = {(m, s): diags[m][s]["test_pos_count"] for m in raw for s in args.seeds}
    nls = {(m, s): diags[m][s]["n_labels_total"] for m in raw for s in args.seeds}
    sanity["drift"] = {
        "test_pos_count_unique": sorted(set(tp.values())),
        "n_labels_total_unique": sorted(set(nls.values())),
        "no_split_drift": len(set(tp.values())) == 1,
        "no_label_drift": len(set(nls.values())) == 1}
    if not sanity["drift"]["no_split_drift"]:
        sanity["flags"].append("SPLIT/LABEL DRIFT: test positive count varies across seeds")
    # per-label AP file presence
    miss = [f"rq5_multiseed_perlabel_ap_{m}_{s}.csv" for m, tag in [("ASL", "ASL_single_head"), ("3B", "3B_transfer")]
            for s in args.seeds if not (RQ5 / f"rq5_multiseed_perlabel_ap_{m}_{s}.csv").exists()]
    sanity["per_label_ap_files_missing"] = miss
    if miss:
        sanity["flags"].append(f"MISSING per-label AP files: {miss}")
    sanity["all_seeds_completed"] = all(s in raw["ASL_single_head"] and s in raw["3B_transfer"] for s in args.seeds)
    sanity["clean"] = (len(sanity["flags"]) == 0 and sanity["all_seeds_completed"]
                       and sanity["drift"]["no_split_drift"] and sanity["drift"]["no_label_drift"])
    (RQ5 / "rq5_multiseed_sanity.json").write_text(json.dumps(sanity, indent=2, default=str))

    # ---------- Table 1: summary mean +- CI ----------
    srows = []
    for model in raw:
        row = {"Model": model, "Seeds": len(args.seeds)}
        for k in METRICS:
            m, h = ci([raw[model][s][k] for s in args.seeds])
            row[k] = f"{m:.4f}±{h:.4f}" if not np.isnan(h) else f"{m:.4f}"
        srows.append(row)
    pd.DataFrame(srows).to_csv(RQ5 / "rq5_multiseed_summary.csv", index=False)

    # ---------- Table 2: paired diff (3B - ASL) ----------
    prows = []
    for k in METRICS:
        a = np.array([raw["ASL_single_head"][s][k] for s in args.seeds], float)
        b = np.array([raw["3B_transfer"][s][k] for s in args.seeds], float)
        diff = b - a
        md, hd = ci(diff.tolist())
        if not np.isnan(hd) and abs(md) > hd:
            winner = "3B" if md > 0 else "ASL"; interp = f"{winner} better (CI excludes 0)"
        else:
            winner = "unresolved"; interp = "CIs overlap 0 (not significant)"
        prows.append({"Metric": k, "ASL_mean": round(float(a.mean()), 4), "3B_mean": round(float(b.mean()), 4),
                      "Delta_mean": round(md, 4), "Delta_CI_halfwidth": round(hd, 4) if not np.isnan(hd) else None,
                      "Winner": winner, "Interpretation": interp})
    pd.DataFrame(prows).to_csv(RQ5 / "rq5_multiseed_pairwise.csv", index=False)

    # ---------- Table 3: stability ----------
    strows = []
    for model in raw:
        for k in METRICS:
            v = np.array([raw[model][s][k] for s in args.seeds], float); v = v[~np.isnan(v)]
            strows.append({"Model": model, "Metric": k, "Mean": round(float(v.mean()), 4),
                           "Std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
                           "Min": round(float(v.min()), 4), "Max": round(float(v.max()), 4),
                           "Notes": "tail (sparse, fragile)" if k in ("serious_rare_ap", "rare", "extreme") else ""})
    pd.DataFrame(strows).to_csv(RQ5 / "rq5_multiseed_stability.csv", index=False)

    # ---------- Table 5: serious-rare seed-by-seed ----------
    srr = []
    for s in args.seeds:
        a = raw["ASL_single_head"][s]["serious_rare_ap"]; b = raw["3B_transfer"][s]["serious_rare_ap"]
        w = "ASL" if a > b else ("3B" if b > a else "tie")
        srr.append({"Seed": s, "ASL_serious_rare": round(a, 4), "3B_serious_rare": round(b, 4),
                    "Winner": w, "Delta_3B_minus_ASL": round(b - a, 4)})
    n_asl = sum(1 for r in srr if r["Winner"] == "ASL"); n_3b = sum(1 for r in srr if r["Winner"] == "3B")
    srr.append({"Seed": "WINS", "ASL_serious_rare": f"ASL={n_asl}", "3B_serious_rare": f"3B={n_3b}",
                "Winner": "FLIPS" if (n_asl and n_3b) else ("ASL" if n_asl else "3B"), "Delta_3B_minus_ASL": ""})
    pd.DataFrame(srr).to_csv(RQ5 / "rq5_multiseed_serious_rare.csv", index=False)

    # ---------- Run manifest / config table ----------
    single = len(args.seeds) == 1
    manifest = {
        "run_type": "SMOKE (single-seed — NO statistical conclusion)" if single else "multi-seed CI",
        "seeds": list(args.seeds), "n_seeds": len(args.seeds),
        "ci_method": "Student t two-sided 95%; paired (3B-ASL) for deltas",
        "split": "FIXED cold-drug inductive (15% drugs held out); seeds vary training/init only",
        "n_train": fixed["n_train"], "n_valid": fixed["n_valid"], "n_test": fixed["n_test"],
        "n_labels": fixed["n_labels"], "n_drugs": int(n_drugs), "n_name_tokens": int(n_tokens),
        "eval_protocol": ("unified for both models; per-label AP computed once; 'absent' band kept "
                          "SEPARATE (NOT remapped to extreme); serious_rare = severity in "
                          "{serious,severe,fatal} AND band in {rare,extreme}"),
        "eval_band_counts": fixed["eval_band_counts"],
        "model_head_band_counts": fixed["model_head_band_counts"],
        "batch_size": BATCH, "optimizer": "AdamW lr=1e-3 weight_decay=1e-5",
        "loss": "AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05) — both models",
        "asl_schedule": "max_epochs=40, patience=5, val-loss early stop",
        "stage3b_schedule": ("phase1 15ep/pat4 (scratch heads) -> warm_start common->{mid,rare,extreme} "
                             "-> phase2 30ep/pat5; summed-band val-loss early stop"),
        "models": {"ASL_single_head": "MultiModalDrugModel (graph+id+name+cat, single head)",
                   "3B_transfer": "StratifiedMultiModalModel (parallel band heads, transfer-init)"},
        "topk": TOPK, "device": str(device),
        "note": ("SMOKE TEST: single seed -> CI halfwidth is 0/NaN by construction; tables are a "
                 "plumbing check only, draw NO robustness conclusion." if single else
                 "Full multi-seed run; CI halfwidths are Student-t 95%."),
    }
    (RQ5 / "rq5_multiseed_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    pd.DataFrame([{"Field": k, "Value": json.dumps(v) if isinstance(v, (dict, list)) else v}
                  for k, v in manifest.items()]).to_csv(RQ5 / "rq5_multiseed_manifest.csv", index=False)

    print("\n" + "=" * 100)
    print(f" RQ5 MULTI-SEED CI — ASL single-head vs 3B transfer ({len(args.seeds)} seeds, fixed cold-drug split)")
    print("=" * 100)
    print(f"\n[Manifest] run_type={manifest['run_type']}")
    print(f"\n[Sanity] clean={sanity['clean']} flags={sanity['flags'] or 'none'} "
          f"no_drift={sanity['drift']['no_split_drift'] and sanity['drift']['no_label_drift']}")
    print("\n[Table 1] mean ± 95% CI"); print(pd.DataFrame(srows).to_string(index=False))
    print("\n[Table 2] paired diff (3B - ASL)"); print(pd.DataFrame(prows).to_string(index=False))
    print("\n[Table 5] serious-rare seed-by-seed"); print(pd.DataFrame(srr).to_string(index=False))
    print(f"\n  total runtime: {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
