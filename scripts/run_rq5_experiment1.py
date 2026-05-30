#!/usr/bin/env python
"""RQ5 Experiment 1 — Delete vs Keep (the decisive baseline comparison).

Three arms, identical frozen-encoder pair features + identical cold-drug split,
differing only in label space + loss:

  A  threshold-deletion : labels with train_freq >= 200 (common band) + BCE
  B  full-label         : all reachable labels                     + BCE
  C  full-label ASL     : all reachable labels                     + Asymmetric Loss

Answers directly: does keeping the long tail with imbalance-aware learning beat
deleting it, especially on rare and serious-rare side effects?

Reports the full metric suite per arm + a clean head-to-head per-band AUPRC
table + training cost, and persists every artifact. Arm A structurally CANNOT
predict mid/rare/extreme labels (it deleted them); those cells are 'N/A(deleted)'
— that absence is the finding, reported honestly, never hidden.

Run:
    python scripts/run_rq5_experiment1.py            # cold-drug (primary)
    python scripts/run_rq5_experiment1.py --split random
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research import losses as L, metrics as M  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_exp1")

RQ5 = ROOT / "artifacts" / "research" / "rq5"
THRESHOLD = 200
BATCH = 2048
MAX_EPOCHS = 40
PATIENCE = 5
TOPK = 15


class Head(nn.Module):
    def __init__(self, in_dim: int, n_out: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_out),
        )

    def forward(self, x):
        return self.net(x)


def build_features(emb_npz: Path, pair_order: pd.DataFrame) -> np.ndarray:
    z = np.load(emb_npz, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    emb = z["emb"].astype(np.float32)
    idx = {rid: i for i, rid in enumerate(ids)}
    n = len(pair_order)
    X = np.zeros((n, emb.shape[1] * 4), dtype=np.float32)
    for i, (a, b) in enumerate(zip(pair_order["ID1"].astype(str),
                                   pair_order["ID2"].astype(str))):
        e1, e2 = emb[idx[a]], emb[idx[b]]
        X[i] = np.concatenate([e1, e2, np.abs(e1 - e2), e1 * e2])
    return X


def train_arm(name, X, Y, cols, split, loss_name, device, band_index):
    """Train one arm on a label-column subset; return test probs + the trained
    column ids + cost stats. Y is a CSR (n_pairs x all_reachable)."""
    Ysub = Y[:, cols].tocsr()
    tr = split == "train"
    va = split == "valid"
    te = split == "test"
    Xtr = torch.tensor(X[tr], device=device)
    Xva = torch.tensor(X[va], device=device)
    Xte = torch.tensor(X[te], device=device)
    Ytr = Ysub[tr]
    Yva = Ysub[va]
    Yte = Ysub[te].toarray().astype(np.float32)

    n_out = len(cols)
    head = Head(X.shape[1], n_out).to(device)
    # positive frequency per kept column (train) for the loss helpers
    pos_freq = torch.tensor(np.asarray(Ytr.sum(0)).ravel(), dtype=torch.float)
    if loss_name == "asl":
        crit = L.AsymmetricLoss()
    elif loss_name == "weighted_bce":
        crit = L.WeightedBCELoss(pos_freq, Xtr.shape[0])
    else:
        crit = L.BCELoss()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-5)

    def batches(Xt, Ycsr, shuffle):
        idx = np.arange(Xt.shape[0])
        if shuffle:
            np.random.shuffle(idx)
        for i in range(0, len(idx), BATCH):
            j = idx[i:i + BATCH]
            yb = torch.tensor(Ycsr[j].toarray(), dtype=torch.float32, device=device)
            yield Xt[j], yb

    t0 = time.time()
    best_val, best_state, bad = -1.0, None, 0
    epochs_run = 0
    for ep in range(MAX_EPOCHS):
        head.train()
        for xb, yb in batches(Xtr, Ytr, True):
            opt.zero_grad()
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        # validation macro-AP (subsample labels for speed if huge)
        head.eval()
        with torch.no_grad():
            pv = torch.sigmoid(head(Xva)).cpu().numpy()
        yv = Yva.toarray().astype(np.float32)
        val_ap = M.macro_micro(yv, pv)["macro_ap"]
        epochs_run = ep + 1
        if val_ap > best_val:
            best_val, best_state, bad = val_ap, {k: v.cpu().clone()
                                                 for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        log.info("  [%s] epoch %d val_macroAP=%.4f%s", name, ep + 1, val_ap,
                 " *" if bad == 0 else "")
    if best_state:
        head.load_state_dict(best_state)
    runtime = time.time() - t0

    head.eval()
    with torch.no_grad():
        prob = torch.sigmoid(head(Xte)).cpu().numpy()
    cost = {"epochs_run": epochs_run, "best_val_macro_ap": round(best_val, 4),
            "runtime_sec": round(runtime, 1), "batch_size": BATCH,
            "n_out_labels": n_out, "n_params": sum(p.numel() for p in head.parameters())}
    return prob, Yte, cost


def evaluate_arm(prob, Yte, cols, band_index):
    """Full metric suite for one arm. Returns (metrics, per_label_df, counts).
    Metrics are computed ONLY over this arm's retained label space; labels the
    arm deleted are never scored as zero -- they are 'not modelable / deleted by
    design' and surfaced via the coverage table, per the interpretation rules."""
    from src.ddi_risk_explorer.research.config import SEVERITY_WEIGHTS
    local = band_index.set_index("col")
    meddra = [local.loc[c, "meddra_id"] for c in cols]
    names = [local.loc[c, "name"] for c in cols]
    bands_local = [local.loc[c, "band"] for c in cols]
    sev_local = [local.loc[c, "severity"] for c in cols]
    trainfreq = [int(local.loc[c, "train_freq"]) for c in cols]
    sev_w = np.array([SEVERITY_WEIGHTS[s] for s in sev_local], dtype=float)

    overall = M.macro_micro(Yte, prob)
    per_band = M.per_band_metrics(Yte, prob, bands_local)
    pr_at_k = M.precision_recall_at_k(Yte, prob, k=TOPK)
    sev_metrics = M.severity_weighted_metrics(Yte, prob, sev_w, k=TOPK)
    ece = M.expected_calibration_error(Yte, prob)
    pl = M.per_label_metrics(Yte, prob)
    ap = pl["ap"]
    n_test_pos = np.asarray(Yte.sum(0)).ravel().astype(int)

    sr_mask = np.array([(s in ("serious", "severe", "fatal")) and
                        (b in ("rare", "extreme"))
                        for s, b in zip(sev_local, bands_local)])
    sr_ap = float(np.nanmean(ap[sr_mask])) if sr_mask.any() else float("nan")
    rare_mask = np.array([b in ("rare", "extreme") for b in bands_local])
    rare_ap = ap[rare_mask]; rare_ap = rare_ap[~np.isnan(rare_ap)]
    ap_thresh = {f"rare_labels_AP>{t}": int((rare_ap > t).sum())
                 for t in (0.05, 0.10, 0.20)}

    per_label_df = pd.DataFrame({
        "meddra_id": meddra, "name": names, "band": bands_local,
        "severity": sev_local, "train_freq": trainfreq,
        "n_test_pos": n_test_pos, "auroc": pl["auroc"], "ap": ap,
    })
    # coverage counts within this arm's space
    evaluated = int((~np.isnan(ap)).sum())               # labels with >=1 test pos
    sr_eval = int(((~np.isnan(ap)) & sr_mask).sum())
    counts = {
        "retained_labels": len(cols),
        "trainable_labels": int(sum(1 for f in trainfreq if f > 0)),
        "absent_from_train": int(sum(1 for f in trainfreq if f == 0)),
        "evaluated_labels": evaluated,
        "serious_rare_evaluated": sr_eval,
    }
    metrics = {
        "micro_auroc": overall["micro_auroc"], "macro_auroc": overall["macro_auroc"],
        "micro_ap": overall["micro_ap"], "macro_ap": overall["macro_ap"],
        "per_band_ap": {b: per_band[b]["macro_ap"] for b in per_band},
        "per_band_nlabels": {b: per_band[b]["n_labels"] for b in per_band},
        "serious_rare_ap": sr_ap,
        "precision_at_k": pr_at_k["precision_at_k"], "recall_at_k": pr_at_k["recall_at_k"],
        "missed_serious_rate": sev_metrics["missed_serious_rate"],
        "n_serious_positives": sev_metrics["n_serious_positives"],
        "calibration_ece": ece, **ap_thresh,
    }
    return metrics, per_label_df, counts


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["cold", "random"], default="cold")
    args = p.parse_args()
    cfg = ResearchConfig()
    device = torch.device(cfg.resolve_device())
    torch.manual_seed(42); np.random.seed(42)

    pair_order = pd.read_csv(RQ5 / "rq5_pair_order.csv",
                             dtype={"pair_id": str, "ID1": str, "ID2": str})
    split = (pair_order["split"] if args.split == "cold"
             else pair_order["split_random"]).to_numpy()
    band_index = pd.read_csv(RQ5 / "rq5_label_band_index.csv",
                             dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_labels.npz").tocsr()
    X = build_features(RQ5 / "rq5_drug_embeddings.npz", pair_order)
    log.info("X=%s Y=%s | split(%s)=%s", X.shape, Y.shape, args.split,
             pd.Series(split).value_counts().to_dict())

    all_cols = np.arange(Y.shape[1])
    common_cols = band_index.loc[band_index["train_freq"] >= THRESHOLD, "col"].to_numpy()
    log.info("arm A common cols: %d | arms B/C all cols: %d",
             len(common_cols), len(all_cols))

    arms = {
        "A_threshold_delete_bce": (common_cols, "bce"),
        "B_full_label_bce": (all_cols, "bce"),
        "C_full_label_asl": (all_cols, "asl"),
    }
    n_reachable = Y.shape[1]
    n_common = len(common_cols)
    n_deleted_by_threshold = n_reachable - n_common  # what arm A removes

    results, costs, counts_all = {}, {}, {}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for name, (cols, loss_name) in arms.items():
        log.info("=== ARM %s (labels=%d, loss=%s) ===", name, len(cols), loss_name)
        prob, Yte, cost = train_arm(name, X, Y, cols, split, loss_name, device, band_index)
        metrics, per_label_df, counts = evaluate_arm(prob, Yte, cols, band_index)
        if torch.cuda.is_available():
            cost["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            torch.cuda.reset_peak_memory_stats()
        results[name] = metrics
        costs[name] = {**cost, "gpu": gpu, "loss": loss_name}
        counts_all[name] = counts
        # persist per-label AP file (the "per-label AP files" deliverable)
        per_label_df.sort_values("ap", ascending=False).to_csv(
            RQ5 / f"rq5_exp1_perlabel_ap_{name}_{args.split}.csv", index=False)
        log.info("  %s: macroAP=%.4f microAP=%.4f serious_rare_AP=%.4f recall@%d=%.4f",
                 name, metrics["macro_ap"], metrics["micro_ap"],
                 metrics["serious_rare_ap"], TOPK, metrics["recall_at_k"])

    # ---- absent-band disclosure values (split limitation, not a model result) ----
    n_absent = int((band_index["band"] == "absent").sum())
    n_absent_serious = int(band_index[(band_index["band"] == "absent") &
                           band_index["severity"].isin(["serious", "severe", "fatal"])].shape[0])

    def cell(name, band):
        v = results[name]["per_band_ap"].get(band)
        if name.startswith("A") and band in ("mid", "rare", "extreme"):
            return "deleted-by-design"
        return "n/a" if (v is None or np.isnan(v)) else f"{v:.4f}"

    # ---- TABLE 1: head-to-head (exact spec) ----
    rows = []
    for name in arms:
        r, c = results[name], counts_all[name]
        is_A = name.startswith("A")
        rows.append({
            "Model": name,
            "Split": args.split,
            "Label Space": "common only (freq>=200)" if is_A else "all reachable",
            "Loss": costs[name]["loss"],
            "Trainable Labels": c["trainable_labels"],
            "Deleted Labels": n_deleted_by_threshold if is_A else 0,
            "Common AUPRC": cell(name, "common"),
            "Mid AUPRC": cell(name, "mid"),
            "Rare AUPRC": cell(name, "rare"),
            "Extreme AUPRC": cell(name, "extreme"),
            "Serious-Rare AUPRC": ("deleted-by-design" if is_A
                                   else f"{r['serious_rare_ap']:.4f}"),
            "Macro AUPRC": f"{r['macro_ap']:.4f}",
            "Micro AUPRC": f"{r['micro_ap']:.4f}",
            "Recall@K": f"{r['recall_at_k']:.4f}",
            "Runtime(s)": costs[name]["runtime_sec"],
        })
    table = pd.DataFrame(rows)
    out = RQ5 / f"rq5_exp1_headtohead_{args.split}.csv"
    table.to_csv(out, index=False)

    # ---- TABLE 2: label coverage (exact spec) ----
    cov_rows = []
    for name in arms:
        c = counts_all[name]
        is_A = name.startswith("A")
        cov_rows.append({
            "Model": name,
            "Total Reachable Labels": n_reachable,
            "Trainable Labels": c["trainable_labels"],
            "Deleted by Threshold": n_deleted_by_threshold if is_A else 0,
            "Absent from Train": c["absent_from_train"],
            "Evaluated Labels": c["evaluated_labels"],
            "Serious-Rare Evaluated Labels": c["serious_rare_evaluated"],
        })
    cov_table = pd.DataFrame(cov_rows)
    cov_out = RQ5 / f"rq5_exp1_label_coverage_{args.split}.csv"
    cov_table.to_csv(cov_out, index=False)

    (RQ5 / f"rq5_exp1_metrics_{args.split}.json").write_text(
        json.dumps({"split": args.split, "stage": "Stage 1: frozen-feature "
                    "head-only delete-vs-keep test", "results": results,
                    "costs": costs, "counts": counts_all,
                    "absent_band": {"labels": n_absent, "serious": n_absent_serious},
                    "n_reachable": n_reachable, "n_common": n_common,
                    "n_deleted_by_threshold": n_deleted_by_threshold},
                   indent=2, default=str))

    print("\n" + "=" * 110)
    print(f" RQ5 EXPERIMENT 1 (Stage 1: frozen-feature, head-only) — DELETE vs KEEP"
          f"  (split={args.split})")
    print("=" * 110)
    print("\n[Table 1] Head-to-head per-band AUPRC")
    print(table.to_string(index=False))
    print("\n[Table 2] Label coverage")
    print(cov_table.to_string(index=False))
    print(f"\n  [split limitation] {n_absent} reachable labels ({n_absent_serious} "
          f"serious/severe/fatal) have ZERO train positives under the {args.split} "
          "split -> untrainable by ANY arm. Reported here as a SPLIT LIMITATION, "
          "excluded from per-band AUPRC columns (data limitation, not a model "
          "failure), never used to penalize a model.")
    print("\nTraining cost:")
    for n, c in costs.items():
        print(f"  {n}: {c['epochs_run']} ep, {c['runtime_sec']}s, "
              f"{c.get('gpu_mem_mb','?')}MB peak, {c['n_out_labels']} labels, "
              f"batch={c['batch_size']}, gpu={c['gpu']}")

    # ---- RQ5 answer (Stage 1; interpretation rules honored) ----
    b, c = results["B_full_label_bce"], results["C_full_label_asl"]
    b_sr, c_sr = b["serious_rare_ap"], c["serious_rare_ap"]
    b_common = b["per_band_ap"].get("common", float("nan"))
    c_common = c["per_band_ap"].get("common", float("nan"))
    asl_helps_tail = (not np.isnan(c_sr) and not np.isnan(b_sr) and c_sr > b_sr)
    asl_keeps_common = (not np.isnan(c_common) and not np.isnan(b_common)
                        and c_common >= b_common - 0.02)  # within 2pp

    if asl_helps_tail and asl_keeps_common:
        verdict = ("ASL (keep-the-tail + imbalance-aware) improves serious-rare "
                   f"AUPRC ({c_sr:.3f} vs BCE {b_sr:.3f}) without destroying common-"
                   f"label AUPRC ({c_common:.3f} vs {b_common:.3f}). Stage 1 supports "
                   "keeping the tail with imbalance-aware learning.")
    elif asl_helps_tail:
        verdict = (f"ASL improves serious-rare AUPRC ({c_sr:.3f} vs {b_sr:.3f}) but "
                   "trades some common-label AUPRC; the keep-the-tail direction is "
                   "supported, the loss balance needs tuning.")
    else:
        verdict = ("In this Stage-1 frozen-feature head-only setup, ASL does NOT beat "
                   f"BCE on serious-rare AUPRC ({c_sr:.3f} vs {b_sr:.3f}). This does "
                   "NOT mean keeping the tail is wrong -- it means the simple head-only "
                   "version is insufficient. Proceed to the planned stronger RQ5 models "
                   "(weighted BCE, focal, DB loss, stratified heads, transfer-init, "
                   "label semantics).")

    save_answer(new_answer(
        "RQ5",
        experiment=f"scripts/run_rq5_experiment1.py (Stage 1, split={args.split}): "
                   "frozen GINE features, head-only; A=threshold-delete+BCE, "
                   "B=full+BCE, C=full+ASL. A is NOT credited for deleted labels.",
        metrics=["per_band_ap", "serious_rare_ap", "macro_ap", "micro_ap",
                 "recall_at_k", "rare_labels_AP>0.05/0.10/0.20", "runtime"],
        key_results={
            "stage": "1 (frozen-feature head-only)",
            "split": args.split,
            "A_label_space": "common only (freq>=200); mid/rare/extreme NOT modelable",
            "A_deleted_labels": n_deleted_by_threshold,
            "split_absent_labels": n_absent,
            "split_absent_serious": n_absent_serious,
            "B_serious_rare_ap": b_sr, "C_serious_rare_ap": c_sr,
            "B_common_ap": b_common, "C_common_ap": c_common,
            "B_rare_AP>0.05": b.get("rare_labels_AP>0.05"),
            "C_rare_AP>0.05": c.get("rare_labels_AP>0.05"),
            "asl_helps_tail": bool(asl_helps_tail),
            "asl_keeps_common": bool(asl_keeps_common),
            "table1_csv": str(out), "table2_csv": str(cov_out),
        },
        evidence_artifacts=[str(out), str(cov_out),
                            str(RQ5 / f"rq5_exp1_metrics_{args.split}.json")]
                           + [str(RQ5 / f"rq5_exp1_perlabel_ap_{n}_{args.split}.csv")
                              for n in arms],
        answer=("RQ5 Stage 1 (a fast controlled test of delete-vs-keep behaviour "
                "using frozen drug features, head-only). Arm A (threshold-delete) "
                f"removes {n_deleted_by_threshold:,} labels and is NOT credited for "
                "them -- mid/rare/extreme/serious-rare are 'deleted-by-design', "
                "reported with its label-space coverage (Table 2), never as zero. "
                "Keeping the full label space (B, C) makes the tail modelable. "
                + verdict),
        limitations="Stage 1 only: frozen-encoder head-only, single seed; not yet "
                    "the stratified/transfer-head architecture. Cold-drug split has "
                    f"{n_absent} train-absent labels ({n_absent_serious} serious) -- a "
                    "split limitation disclosed in Table 2, not used to penalize "
                    "models. Random split is sanity-only, not a generalization claim.",
        next_step="Stage 2: weighted BCE, focal loss, Distribution-Balanced loss; "
                  "Stage 3: frequency-stratified parallel heads + transfer init + "
                  "optional label-semantic embeddings.",
        addendum=(
            "**Stage 1 Scope Boundary.** This experiment uses *frozen* drug "
            "features (the pretrained GINE encoder) and *head-only* classifiers. "
            "It tests delete-vs-keep behaviour only. It does NOT yet test the full "
            "proposed long-tail architecture. Conclusions are limited to (a) whether "
            "tail preservation is feasible and (b) whether full-label ASL improves "
            "the full-label BCE baseline. The next stage remains Distribution-"
            "Balanced loss, focal loss, frequency-stratified parallel heads, "
            "transfer initialization, and label-semantic embeddings.\n\n"
            "**Failure Interpretation Rule.** If ASL does not beat BCE on rare or "
            "serious-rare labels, this is interpreted as *'simple head-only "
            "imbalance correction is insufficient'* -- NOT as *'rare-label "
            "preservation failed'*. The delete-vs-keep finding (that arm A cannot "
            "predict the deleted tail at all) is independent of which keep-the-tail "
            "loss wins."
        ),
    ), cfg.reports_dir)
    print(f"\n[Table 1] -> {out}\n[Table 2] -> {cov_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
