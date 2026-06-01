#!/usr/bin/env python
"""Phase 4 — calibration + top-K serious-rare triage evaluation (NO training).

Evaluation/operating-point analysis ONLY, over the materialized full-data no-drop
Stage-2 ASL checkpoint's predictions on the held-out COLD-DRUG TEST split. No model change,
no retraining, no new predictor. Answers: are scores calibrated probabilities or ranking
signals? is Top-K serious-rare retrieval useful? is the High/Med/Low heuristic enriched?

Outputs (artifacts/research/product_eval/):
  phase4_calibration.csv            per band-group: Brier, ECE, n_cells, n_pos
  phase4_reliability_bins.csv       per group/bin: mean_pred, observed_freq, count
  phase4_topk_triage.csv            K in {5,10,15,25,50}: SR recall/precision, surfaced, overload
  phase4_priority_validation.csv    High/Med/Low pair buckets: SR + known-signal enrichment
  phase4_demo_validation.json       the 5 curated demo cases
  phase4_report.md                  findings + decision-rule application
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel, build_drug_feature_tensors  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
TABLES = ROOT / "artifacts" / "research" / "tables"
CKPT = ROOT / "artifacts" / "checkpoints" / "rq5_asl_fulldata.pt"
OUT = ROOT / "artifacts" / "research" / "product_eval"
SERIOUS = ("serious", "severe", "fatal")
KS = [5, 10, 15, 25, 50]
NBINS = 15
BATCH = 2048


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    c = ck["model_config"]; ff = ck["feature_files"]
    idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str}); id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep = pd.read_csv(ROOT / ff["representation_map"], dtype={"rxnorm_id": str})
    feats, row_of, _, _ = build_drug_feature_tensors(rep, id_vocab, ROOT / ff["name_tokens"],
                                                     ROOT / ff["graph_emb_npz"], ff["categories"], device)
    model = MultiModalDrugModel(c["n_drugs"], c["n_tokens"], c["n_categories"], c["n_labels"],
                                use_graph=c["use_graph"], use_id=c["use_id"], use_name=c["use_name"], use_cat=c["use_cat"])
    model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    split = pairs["split"].to_numpy()
    tr = np.where(split == "train")[0]; te = np.where(split == "test")[0]
    tfreq = np.asarray(Y[tr].sum(0)).ravel()
    bi = pd.read_csv(ROOT / ff["label_band_index"], dtype={"meddra_id": str}).sort_values("col").reset_index(drop=True)
    band = np.array([band_of(int(tfreq[col])) for col in bi["col"].to_numpy()])
    sev = bi["severity"].to_numpy()
    sr_mask = np.array([(s in SERIOUS) and (b in ("rare", "extreme")) for s, b in zip(sev, band)])
    common_mask = band == "common"
    sig = pd.read_csv(TABLES / "rq6_label_signals.csv", dtype={"meddra_id": str})
    known_by_mid = {r["meddra_id"]: (int(float(r["n_signal_pairs"])) > 0 and float(r["max_prr"]) >= 2.0)
                    for _, r in sig.iterrows()}
    known_mask = np.array([known_by_mid.get(m, False) for m in bi["meddra_id"]])
    n_labels = Y.shape[1]

    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)

    groups = {"all": np.ones(n_labels, bool), "common": common_mask,
              "rare": band == "rare", "extreme": band == "extreme", "serious_rare": sr_mask}
    bins = {g: {"count": np.zeros(NBINS), "pred": np.zeros(NBINS), "true": np.zeros(NBINS),
                "brier": 0.0, "n": 0, "npos": 0} for g in groups}
    # top-K accumulators
    sr_recall = {k: [] for k in KS}; sr_prec = {k: [] for k in KS}
    common_slots = {k: 0 for k in KS}; total_slots = {k: 0 for k in KS}
    surfaced_sr = {k: set() for k in KS}; surfaced_known = {k: set() for k in KS}
    # pair-priority (top-15 heuristic, the product rule)
    prio_rows = []

    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(te), BATCH):
            idx = te[s:s + BATCH]; jt = torch.tensor(idx, device=device)
            prob = torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy().astype(np.float32)  # (B, L)
            Yb = Y[idx].toarray().astype(np.float32)
            # calibration per group
            for g, gm in groups.items():
                p = prob[:, gm].ravel(); y = Yb[:, gm].ravel()
                bidx = np.minimum((p * NBINS).astype(int), NBINS - 1)
                bins[g]["count"] += np.bincount(bidx, minlength=NBINS)
                bins[g]["pred"] += np.bincount(bidx, weights=p, minlength=NBINS)
                bins[g]["true"] += np.bincount(bidx, weights=y, minlength=NBINS)
                bins[g]["brier"] += float(np.sum((p - y) ** 2)); bins[g]["n"] += p.size; bins[g]["npos"] += int(y.sum())
            # top-K per row
            topord = np.argsort(-prob, axis=1)[:, :max(KS)]
            for ri in range(prob.shape[0]):
                order = topord[ri]; yt = Yb[ri]
                sr_pos = np.where((yt > 0) & sr_mask)[0]
                for k in KS:
                    tk = order[:k]
                    in_sr = sr_mask[tk]; hit_sr = (yt[tk] > 0) & in_sr
                    total_slots[k] += k; common_slots[k] += int(common_mask[tk].sum())
                    surfaced_sr[k].update(tk[in_sr].tolist()); surfaced_known[k].update(tk[known_mask[tk]].tolist())
                    sr_prec[k].append(hit_sr.sum() / k)
                    if sr_pos.size:
                        sr_recall[k].append(np.isin(sr_pos, tk).sum() / sr_pos.size)
                # pair priority via top-15 heuristic
                t15 = order[:15]
                any_sr = bool(sr_mask[t15].any()); any_serious = bool(np.isin(sev[t15], SERIOUS).any())
                top_score = float(prob[ri, order[0]])
                prio = "high" if any_sr else ("medium" if (any_serious or top_score >= 0.8) else "low")
                prio_rows.append({"priority": prio,
                                  "has_true_serious_rare": int(((yt > 0) & sr_mask).any()),
                                  "has_known_top15": int(known_mask[t15].any()),
                                  "n_true_pos": int((yt > 0).sum())})
            print(f"  test {min(s+BATCH,len(te))}/{len(te)}", flush=True)

    # ---- calibration tables ----
    cal_rows, rel_rows = [], []
    for g in groups:
        b = bins[g]; N = b["n"]
        mean_pred = np.where(b["count"] > 0, b["pred"] / np.maximum(b["count"], 1), 0)
        obs = np.where(b["count"] > 0, b["true"] / np.maximum(b["count"], 1), 0)
        ece = float(np.sum(b["count"] / max(N, 1) * np.abs(mean_pred - obs)))
        brier = b["brier"] / max(N, 1)
        cal_rows.append({"group": g, "n_cells": int(N), "n_positives": int(b["npos"]),
                         "pos_rate": round(b["npos"] / max(N, 1), 6), "brier": round(brier, 6),
                         "ece": round(ece, 6), "mean_pred_overall": round(float(b["pred"].sum() / max(N, 1)), 6)})
        for bi_ in range(NBINS):
            if b["count"][bi_] > 0:
                rel_rows.append({"group": g, "bin": bi_, "bin_lo": round(bi_ / NBINS, 3),
                                 "mean_pred": round(float(mean_pred[bi_]), 5),
                                 "observed_freq": round(float(obs[bi_]), 5), "count": int(b["count"][bi_])})
    pd.DataFrame(cal_rows).to_csv(OUT / "phase4_calibration.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(OUT / "phase4_reliability_bins.csv", index=False)

    # ---- top-K triage ----
    tk_rows = []
    for k in KS:
        tk_rows.append({"K": k, "sr_recall_at_k": round(float(np.mean(sr_recall[k])) if sr_recall[k] else 0.0, 5),
                        "sr_precision_at_k": round(float(np.mean(sr_prec[k])), 6),
                        "n_serious_rare_labels_surfaced": len(surfaced_sr[k]),
                        "n_known_signal_labels_surfaced": len(surfaced_known[k]),
                        "common_slot_fraction": round(common_slots[k] / max(total_slots[k], 1), 4),
                        "n_pairs_with_true_sr": len(sr_recall[k])})
    pd.DataFrame(tk_rows).to_csv(OUT / "phase4_topk_triage.csv", index=False)

    # ---- priority validation (pair-level) ----
    pdf = pd.DataFrame(prio_rows)
    pv_rows = []
    for prio in ["high", "medium", "low"]:
        sub = pdf[pdf["priority"] == prio]
        n = len(sub)
        pv_rows.append({"priority": prio, "n_pairs": n,
                        "pct_of_pairs": round(100 * n / max(len(pdf), 1), 2),
                        "frac_with_true_serious_rare": round(sub["has_true_serious_rare"].mean() if n else 0, 4),
                        "frac_with_known_top15": round(sub["has_known_top15"].mean() if n else 0, 4),
                        "mean_true_positives": round(sub["n_true_pos"].mean() if n else 0, 3)})
    base_sr = pdf["has_true_serious_rare"].mean()
    pv = pd.DataFrame(pv_rows); pv["sr_enrichment_vs_base"] = (pv["frac_with_true_serious_rare"] / max(base_sr, 1e-9)).round(3)
    pv.to_csv(OUT / "phase4_priority_validation.csv", index=False)

    summary = {"calibration": cal_rows, "topk": tk_rows, "priority": pv.to_dict("records"),
               "base_rate_pairs_with_true_serious_rare": round(float(base_sr), 4),
               "runtime_min": round((time.time() - t0) / 60, 1), "n_test_pairs": int(len(te))}
    (OUT / "phase4_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== CALIBRATION ===\n" + pd.DataFrame(cal_rows).to_string(index=False))
    print("\n=== TOP-K TRIAGE ===\n" + pd.DataFrame(tk_rows).to_string(index=False))
    print("\n=== PRIORITY VALIDATION ===\n" + pv.to_string(index=False))
    print(f"\nbase serious-rare pair rate={base_sr:.4f}  runtime={summary['runtime_min']} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
