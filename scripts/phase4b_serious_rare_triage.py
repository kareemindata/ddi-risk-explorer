#!/usr/bin/env python
"""Phase 4b — serious-rare-restricted triage + revised priority (NO training).

Phase 4 showed: scores are uncalibrated ranking signals; GLOBAL top-K is 100% common-band
(serious-rare never surfaces); the global-top-K priority heuristic collapses to all-medium
with zero enrichment. This pass (per the decision rule "revise transparently and rerun")
evaluates the SERIOUS-RARE-RESTRICTED ranking and benchmarks a model-driven vs an
evidence-driven (RQ6 known-signal) priority — reporting absolutes, not just ratios.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel, build_drug_feature_tensors  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
TABLES = ROOT / "artifacts" / "research" / "tables"
CKPT = ROOT / "artifacts" / "checkpoints" / "rq5_asl_fulldata.pt"
OUT = ROOT / "artifacts" / "research" / "product_eval"
SERIOUS = ("serious", "severe", "fatal")
KS = [5, 10, 15, 25, 50]
BATCH = 2048


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    c = ck["model_config"]; ff = ck["feature_files"]
    idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str}); idv_ = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep = pd.read_csv(ROOT / ff["representation_map"], dtype={"rxnorm_id": str})
    feats, row_of, _, _ = build_drug_feature_tensors(rep, idv_, ROOT / ff["name_tokens"],
                                                     ROOT / ff["graph_emb_npz"], ff["categories"], device)
    model = MultiModalDrugModel(c["n_drugs"], c["n_tokens"], c["n_categories"], c["n_labels"],
                                use_graph=c["use_graph"], use_id=c["use_id"], use_name=c["use_name"], use_cat=c["use_cat"])
    model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    split = pairs["split"].to_numpy(); tr = np.where(split == "train")[0]; te = np.where(split == "test")[0]
    tfreq = np.asarray(Y[tr].sum(0)).ravel()
    bi = pd.read_csv(ROOT / ff["label_band_index"], dtype={"meddra_id": str}).sort_values("col").reset_index(drop=True)
    band = np.array([band_of(int(tfreq[col])) for col in bi["col"].to_numpy()]); sev = bi["severity"].to_numpy()
    sr_mask = np.array([(s in SERIOUS) and (b in ("rare", "extreme")) for s, b in zip(sev, band)])
    sr_cols = np.where(sr_mask)[0]
    sig = pd.read_csv(TABLES / "rq6_label_signals.csv", dtype={"meddra_id": str})
    known = {r["meddra_id"]: (int(float(r["n_signal_pairs"])) > 0 and float(r["max_prr"]) >= 2.0) for _, r in sig.iterrows()}
    known_mask = np.array([known.get(m, False) for m in bi["meddra_id"]])
    sr_known_cols = sr_cols[known_mask[sr_cols]]            # serious-rare labels that ARE known PV signals
    print(f"serious-rare labels: {sr_cols.size}  (of which known RQ6 signal: {sr_known_cols.size})")

    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)

    sr_recall = {k: [] for k in KS}; sr_prec = {k: [] for k in KS}
    rows = []  # per pair: max_sr_score, known_in_srtop15, has_true_sr, true_sr_in_srtop15(K-list)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(te), BATCH):
            idx = te[s:s + BATCH]; jt = torch.tensor(idx, device=device)
            prob = torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy().astype(np.float32)
            Yb = Y[idx].toarray().astype(np.float32)
            sr_prob = prob[:, sr_cols]                       # (B, n_sr) restricted
            sr_y = Yb[:, sr_cols]
            order = np.argsort(-sr_prob, axis=1)             # rank within serious-rare labels
            for ri in range(prob.shape[0]):
                o = order[ri]; yt = sr_y[ri]
                pos = np.where(yt > 0)[0]
                for k in KS:
                    tk = o[:k]
                    sr_prec[k].append((yt[tk] > 0).sum() / k)
                    if pos.size:
                        sr_recall[k].append(np.isin(pos, tk).sum() / pos.size)
                top15 = sr_cols[o[:15]]
                rows.append({"max_sr_score": float(sr_prob[ri].max()),
                             "known_in_srtop15": int(known_mask[top15].any()),
                             "has_true_sr": int(pos.size > 0)})
            print(f"  {min(s+BATCH,len(te))}/{len(te)}", flush=True)

    # ---- serious-rare-RESTRICTED top-K (absolute) ----
    tk = pd.DataFrame([{"K": k, "sr_restricted_recall_at_k": round(float(np.mean(sr_recall[k])), 5),
                        "sr_restricted_precision_at_k": round(float(np.mean(sr_prec[k])), 6),
                        "n_pairs_with_true_sr": len(sr_recall[k])} for k in KS])
    tk.to_csv(OUT / "phase4b_sr_restricted_topk.csv", index=False)

    df = pd.DataFrame(rows); base = df["has_true_sr"].mean()
    # ---- driver comparison: model-driven (top-decile max_sr_score) vs evidence-driven (known_in_srtop15) ----
    thr90 = float(np.quantile(df["max_sr_score"], 0.90))
    model_top = df[df["max_sr_score"] >= thr90]; evid = df[df["known_in_srtop15"] == 1]
    drivers = pd.DataFrame([
        {"driver": "base rate (all pairs)", "n_pairs": len(df), "frac_with_true_sr": round(base, 4),
         "enrichment_vs_base": 1.0},
        {"driver": "model-driven (max_sr_score >= p90)", "n_pairs": len(model_top),
         "frac_with_true_sr": round(model_top["has_true_sr"].mean(), 4),
         "enrichment_vs_base": round(model_top["has_true_sr"].mean() / max(base, 1e-9), 3)},
        {"driver": "evidence-driven (known RQ6 signal in sr-top-15)", "n_pairs": len(evid),
         "frac_with_true_sr": round(evid["has_true_sr"].mean() if len(evid) else 0, 4),
         "enrichment_vs_base": round((evid["has_true_sr"].mean() / max(base, 1e-9)) if len(evid) else 0, 3)},
    ])
    drivers.to_csv(OUT / "phase4b_priority_drivers.csv", index=False)

    # ---- REVISED priority (data-driven; see report) ----
    # Phase-4b finding INVERTS the prior hypothesis: "known RQ6 signal in sr-top-15" is
    # NON-discriminative (almost every pair has one; 309/1098 sr labels are known signals,
    # ~99% coverage in a 15-list). The only discriminating driver is the model's
    # serious-rare-RESTRICTED score (2.18x enrichment at the top decile). So the revised
    # heuristic ranks by max serious-rare score percentile (model = the driver here, but it
    # is an UNCALIBRATED ranking signal at the noise floor; known-signal/severity shown as
    # context, not as the discriminator).
    thr50 = float(np.quantile(df["max_sr_score"], 0.50))
    def revised(r):
        if r["max_sr_score"] >= thr90:
            return "high"
        if r["max_sr_score"] >= thr50:
            return "medium"
        return "low"
    df["revised_priority"] = df.apply(revised, axis=1)
    rev = []
    for p in ["high", "medium", "low"]:
        sub = df[df["revised_priority"] == p]
        rev.append({"priority": p, "n_pairs": len(sub), "pct": round(100 * len(sub) / len(df), 2),
                    "frac_with_true_sr": round(sub["has_true_sr"].mean() if len(sub) else 0, 4),
                    "enrichment_vs_base": round((sub["has_true_sr"].mean() / max(base, 1e-9)) if len(sub) else 0, 3)})
    rev = pd.DataFrame(rev); rev.to_csv(OUT / "phase4b_revised_priority_validation.csv", index=False)

    cfg = {"max_sr_score_p90": round(thr90, 5), "max_sr_score_p50": round(thr50, 5),
           "base_serious_rare_pair_rate": round(float(base), 4),
           "n_serious_rare_labels": int(sr_cols.size), "n_serious_rare_known_signal": int(sr_known_cols.size),
           "revised_rule": ("Serious-rare triage ranks pairs by their serious-rare-RESTRICTED max model score "
                            "(NOT global top-K, which is 100% common-band). HIGH = max serious-rare score >= p90 "
                            "(~2.2x enriched for a true serious-rare event vs base); MEDIUM = >= p50; LOW otherwise. "
                            "This is an UNCALIBRATED ranking signal at the noise floor (multi-seed serious-rare "
                            "AUPRC ~0.001); known RQ6 signal + clinical severity are shown as context but are "
                            "NON-discriminative at the pair level (~99% of pairs carry a known sr label). NOT a "
                            "calibrated probability."),
           "runtime_min": round((time.time() - t0) / 60, 1)}
    (OUT / "phase4_priority_thresholds.json").write_text(json.dumps(cfg, indent=2, default=str))

    print("\n=== SR-RESTRICTED TOP-K (absolute) ===\n" + tk.to_string(index=False))
    print("\n=== PRIORITY DRIVERS (model vs evidence) ===\n" + drivers.to_string(index=False))
    print("\n=== REVISED PRIORITY VALIDATION ===\n" + rev.to_string(index=False))
    print(f"\nbase sr pair rate={base:.4f}  p90 max_sr_score={thr90:.4f}  runtime={cfg['runtime_min']} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
