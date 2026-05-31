#!/usr/bin/env python
"""RQ5 full-data, multi-modal experiments (no pair removed).

Arms (all on the SAME full 211,989-pair cold-drug split unless noted):
  A  threshold-delete  : common labels (train_freq>=200) only, hybrid feats, BCE
  B  full-data id/name/category (NO graph) : all pairs+labels, BCE  [feasibility]
  C  full-data HYBRID  : graph(if avail)+id+name+category+flags, all, BCE
  D  graph-only ABLATION: graph feats only, TWO-GRAPH pairs only, all labels, BCE
  E  full-data HYBRID + ASL : imbalance-aware loss on the full pair space

Reports Table 1 (head-to-head per-band AUPRC) + Table 2 (label coverage) + per-
label AP files, honoring the locked interpretation rules: arm A is never credited
for deleted labels; arm D is an ablation, never the main claim; train-absent
labels are a split limitation, not a model failure.

Run:
    python scripts/run_rq5_fulldata_experiments.py --arms B C
    python scripts/run_rq5_fulldata_experiments.py --arms A B C D E --split cold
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

from src.ddi_risk_explorer.research.config import (  # noqa: E402
    ResearchConfig, SEVERITY_WEIGHTS, band_of)
from src.ddi_risk_explorer.research import losses as L, metrics as M  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    MultiModalDrugModel, build_drug_feature_tensors)
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_full")

RQ5 = ROOT / "artifacts" / "research" / "rq5"
THRESHOLD = 200
BATCH = 4096
MAX_EPOCHS = 40
PATIENCE = 5
TOPK = 15
CATEGORIES = ["small_molecule", "small_molecule_unmapped", "inorganic",
              "biologic", "vaccine", "combination", "other_nongraph"]

ALL_MODES = dict(use_graph=True, use_id=True, use_name=True, use_cat=True)
ARMS = {
    "A_threshold_delete":      dict(labels="common", pairs="all",  modes=ALL_MODES, loss="bce"),
    "B_fulldata_id_name_cat":  dict(labels="all",    pairs="all",  modes=dict(use_graph=False, use_id=True, use_name=True, use_cat=True), loss="bce"),
    "C_fulldata_hybrid":       dict(labels="all",    pairs="all",  modes=ALL_MODES, loss="bce"),
    "D_graph_only_ablation":   dict(labels="all",    pairs="two_graph", modes=dict(use_graph=True, use_id=False, use_name=False, use_cat=False), loss="bce"),
    "E_fulldata_hybrid_asl":   dict(labels="all",    pairs="all",  modes=ALL_MODES, loss="asl"),
    # Stage 2 (imbalance-aware losses on the main full-data hybrid system)
    "F_fulldata_hybrid_weighted_bce": dict(labels="all", pairs="all", modes=ALL_MODES, loss="weighted_bce"),
    "G_fulldata_hybrid_focal":        dict(labels="all", pairs="all", modes=ALL_MODES, loss="focal"),
    "H_fulldata_hybrid_db":           dict(labels="all", pairs="all", modes=ALL_MODES, loss="db"),
}


def train_arm(name, spec, feats, d1, d2, Y, split, pair_mask, cols, band_index,
              n_drugs, n_tokens, device):
    rows = np.where(pair_mask)[0]
    sp_rows = split[rows]
    tr = rows[sp_rows == "train"]; va = rows[sp_rows == "valid"]; te = rows[sp_rows == "test"]
    Ysub = Y[:, cols].tocsr()

    model = MultiModalDrugModel(
        n_drugs=n_drugs, n_tokens=n_tokens, n_categories=len(CATEGORIES),
        n_labels=len(cols), **spec["modes"]).to(device)
    pos = torch.tensor(np.asarray(Ysub[tr].sum(0)).ravel(), dtype=torch.float)
    crit = L.build_loss(spec["loss"], pos_freq=pos, n_samples=int(len(tr))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    d1t, d2t = torch.tensor(d1, device=device), torch.tensor(d2, device=device)

    def run_split(idx, train=False):
        if train:
            model.train()
        else:
            model.eval()
        order = np.random.permutation(idx) if train else idx
        outs = []
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]
            jt = torch.tensor(j, device=device)
            logit = model(feats, d1t[jt], d2t[jt])
            if train:
                yb = torch.tensor(Ysub[j].toarray(), dtype=torch.float32, device=device)
                loss = crit(logit, yb)
                opt.zero_grad(); loss.backward(); opt.step()
            else:
                outs.append(torch.sigmoid(logit).detach().cpu().numpy())
        return np.concatenate(outs) if outs else None

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, nb = 0.0, 0
        for i in range(0, len(va), BATCH):
            j = va[i:i + BATCH]
            jt = torch.tensor(j, device=device)
            logit = model(feats, d1t[jt], d2t[jt])
            yb = torch.tensor(Ysub[j].toarray(), dtype=torch.float32, device=device)
            tot += float(crit(logit, yb)); nb += 1
        return tot / max(nb, 1)

    t0 = time.time(); best, best_state, bad, ep_run = float("inf"), None, 0, 0
    for ep in range(MAX_EPOCHS):
        run_split(tr, train=True)
        vl = val_loss()              # cheap early-stopping signal (lower = better)
        ep_run = ep + 1
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        log.info("  [%s] ep %d val_loss=%.5f%s", name, ep + 1, vl, " *" if bad == 0 else "")
    if best_state:
        model.load_state_dict(best_state)
    runtime = time.time() - t0
    prob = run_split(te)
    Yte = Ysub[te].toarray().astype(np.float32)
    cost = {"epochs_run": ep_run, "best_val_loss": round(float(best), 5),
            "runtime_sec": round(runtime, 1), "batch_size": BATCH,
            "n_out_labels": len(cols), "n_train_pairs": int(len(tr)),
            "n_test_pairs": int(len(te)), "n_params": sum(p.numel() for p in model.parameters())}
    return prob, Yte, cost


def evaluate_arm(prob, Yte, cols, band_index):
    local = band_index.set_index("col")
    meddra = [local.loc[c, "meddra_id"] for c in cols]
    names = [local.loc[c, "name"] for c in cols]
    bands = [local.loc[c, "band"] for c in cols]
    sev = [local.loc[c, "severity"] for c in cols]
    tf = [int(local.loc[c, "train_freq"]) for c in cols]
    sev_w = np.array([SEVERITY_WEIGHTS[s] for s in sev], float)

    overall = M.macro_micro(Yte, prob)
    per_band = M.per_band_metrics(Yte, prob, bands)
    prk = M.precision_recall_at_k(Yte, prob, k=TOPK)
    sm = M.severity_weighted_metrics(Yte, prob, sev_w, k=TOPK)
    pl = M.per_label_metrics(Yte, prob); ap = pl["ap"]
    n_test_pos = np.asarray(Yte.sum(0)).ravel().astype(int)
    sr = np.array([(s in ("serious", "severe", "fatal")) and (b in ("rare", "extreme"))
                   for s, b in zip(sev, bands)])
    sr_ap = float(np.nanmean(ap[sr])) if sr.any() else float("nan")
    rare = np.array([b in ("rare", "extreme") for b in bands])
    rap = ap[rare]; rap = rap[~np.isnan(rap)]
    per_label_df = pd.DataFrame({"meddra_id": meddra, "name": names, "band": bands,
                                 "severity": sev, "train_freq": tf,
                                 "n_test_pos": n_test_pos, "auroc": pl["auroc"], "ap": ap})
    counts = {"retained_labels": len(cols),
              "trainable_labels": int(sum(1 for f in tf if f > 0)),
              "absent_from_train": int(sum(1 for f in tf if f == 0)),
              "evaluated_labels": int((~np.isnan(ap)).sum()),
              "serious_rare_evaluated": int(((~np.isnan(ap)) & sr).sum())}
    metrics = {"micro_auroc": overall["micro_auroc"], "macro_auroc": overall["macro_auroc"],
               "micro_ap": overall["micro_ap"], "macro_ap": overall["macro_ap"],
               "per_band_ap": {b: per_band[b]["macro_ap"] for b in per_band},
               "serious_rare_ap": sr_ap, "recall_at_k": prk["recall_at_k"],
               "precision_at_k": prk["precision_at_k"],
               "missed_serious_rate": sm["missed_serious_rate"],
               **{f"rare_AP>{t}": int((rap > t).sum()) for t in (0.05, 0.10, 0.20)}}
    return metrics, per_label_df, counts


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--split", choices=["cold", "random"], default="cold")
    args = p.parse_args()
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())
    torch.manual_seed(42); np.random.seed(42)

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        dtype={"pair_id": str, "ID1": str, "ID2": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr()
    Y.data = np.ones_like(Y.data)   # binarize: source has duplicate (pair,SE) rows
    id_vocab = dict(zip(pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})["rxnorm_id"],
                        range(10**9)))
    id_vocab = {k: i for i, k in enumerate(id_vocab)}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json",
        RQ5 / "rq5_drug_graph_emb.npz", CATEGORIES, device)
    n_drugs = len(id_vocab)

    d1 = pairs["ID1"].map(row_of).to_numpy()
    d2 = pairs["ID2"].map(row_of).to_numpy()

    # split: cold-drug (primary, from prep) OR random pair-level (sanity benchmark)
    if args.split == "random":
        rng = np.random.default_rng(42)
        idx = np.arange(len(pairs)); rng.shuffle(idx)
        n_test, n_val = int(0.15 * len(idx)), int(0.10 * len(idx))
        split = np.array(["train"] * len(pairs), dtype=object)
        split[idx[:n_test]] = "test"; split[idx[n_test:n_test + n_val]] = "valid"
    else:
        split = pairs["split"].to_numpy()

    # Recompute label train-frequency + band ON THIS SPLIT (band is a function of
    # the split's training prevalence, so cold and random must each use their own).
    train_rows = np.where(split == "train")[0]
    tf = np.asarray(Y[train_rows].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tf[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]

    common_cols = band_index.loc[band_index["train_freq"] >= THRESHOLD, "col"].to_numpy()
    all_cols = np.arange(Y.shape[1])
    n_deleted_by_threshold = Y.shape[1] - len(common_cols)
    n_absent = int((band_index["band"] == "absent").sum())
    n_absent_serious = int(band_index[(band_index["band"] == "absent") &
                           band_index["severity"].isin(["serious", "severe", "fatal"])].shape[0])

    # Merge with any previously-computed arms (same split) so a partial re-run
    # (e.g. only the Stage 2 losses) keeps the earlier deterministic arms.
    results, costs, counts_all = {}, {}, {}
    sfx0 = "" if args.split == "cold" else f"_{args.split}"
    prev = RQ5 / f"rq5_full_metrics{sfx0}.json"
    if prev.exists():
        pj = json.loads(prev.read_text())
        results.update(pj.get("results", {})); costs.update(pj.get("costs", {}))
        counts_all.update(pj.get("counts", {}))
        log.info("merged %d previously-computed arms: %s", len(results), list(results))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for name in args.arms:
        spec = ARMS[name]
        cols = common_cols if spec["labels"] == "common" else all_cols
        pair_mask = (pairs["modality"] == "two_graph").to_numpy() if spec["pairs"] == "two_graph" \
            else np.ones(len(pairs), bool)
        log.info("=== ARM %s | labels=%d pairs=%d modes=%s loss=%s ===",
                 name, len(cols), int(pair_mask.sum()), spec["modes"], spec["loss"])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        prob, Yte, cost = train_arm(name, spec, feats, d1, d2, Y, split, pair_mask,
                                    cols, band_index, n_drugs, n_tokens, device)
        metrics, per_label_df, counts = evaluate_arm(prob, Yte, cols, band_index)
        if torch.cuda.is_available():
            cost["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        results[name], costs[name], counts_all[name] = metrics, {**cost, "gpu": gpu, "loss": spec["loss"]}, counts
        sfx = "" if args.split == "cold" else f"_{args.split}"
        per_label_df.sort_values("ap", ascending=False).to_csv(
            RQ5 / f"rq5_full_perlabel_ap_{name}{sfx}.csv", index=False)
        log.info("  %s macroAP=%.4f microAP=%.4f serious_rare_AP=%.4f recall@%d=%.4f",
                 name, metrics["macro_ap"], metrics["micro_ap"], metrics["serious_rare_ap"],
                 TOPK, metrics["recall_at_k"])

    # ---- Table 1 + Table 2 ----
    def cell(name, band):
        if name.startswith("A") and band in ("mid", "rare", "extreme"):
            return "deleted-by-design"
        v = results[name]["per_band_ap"].get(band)
        return "n/a" if (v is None or np.isnan(v)) else f"{v:.4f}"

    t1, t2 = [], []
    present = [a for a in ARMS if a in results]   # all arms present (ARMS order)
    for name in present:
        r, c, ct, spec = results[name], costs[name], counts_all[name], ARMS[name]
        isA = name.startswith("A"); isD = name.startswith("D")
        t1.append({"Model": name, "Split": args.split,
                   "Label Space": "common only" if isA else "all reachable",
                   "Pairs": "two-graph only (ablation)" if isD else "ALL (full data)",
                   "Loss": c["loss"], "Trainable Labels": ct["trainable_labels"],
                   "Deleted Labels": n_deleted_by_threshold if isA else 0,
                   "Common AUPRC": cell(name, "common"), "Mid AUPRC": cell(name, "mid"),
                   "Rare AUPRC": cell(name, "rare"), "Extreme AUPRC": cell(name, "extreme"),
                   "Serious-Rare AUPRC": ("deleted-by-design" if isA else f"{r['serious_rare_ap']:.4f}"),
                   "Macro AUPRC": f"{r['macro_ap']:.4f}", "Micro AUPRC": f"{r['micro_ap']:.4f}",
                   "Recall@K": f"{r['recall_at_k']:.4f}", "Runtime(s)": c["runtime_sec"]})
        t2.append({"Model": name, "Total Reachable Labels": Y.shape[1],
                   "Trainable Labels": ct["trainable_labels"],
                   "Deleted by Threshold": n_deleted_by_threshold if isA else 0,
                   "Absent from Train": ct["absent_from_train"],
                   "Evaluated Labels": ct["evaluated_labels"],
                   "Serious-Rare Evaluated Labels": ct["serious_rare_evaluated"],
                   "Pairs Used": c["n_train_pairs"] + c["n_test_pairs"]})
    sfx = "" if args.split == "cold" else f"_{args.split}"
    table1 = pd.DataFrame(t1); table2 = pd.DataFrame(t2)
    table1.to_csv(RQ5 / f"rq5_full_headtohead{sfx}.csv", index=False)
    table2.to_csv(RQ5 / f"rq5_full_label_coverage{sfx}.csv", index=False)
    (RQ5 / f"rq5_full_metrics{sfx}.json").write_text(json.dumps(
        {"stage": "full-data multi-modal", "split": args.split, "results": results,
         "costs": costs, "counts": counts_all,
         "absent_band": {"labels": n_absent, "serious": n_absent_serious}}, indent=2, default=str))

    print("\n" + "=" * 120)
    print(f" RQ5 FULL-DATA MULTI-MODAL — split={args.split}  (no pair removed; D is ablation)")
    print("=" * 120)
    print("\n[Table 1] Head-to-head per-band AUPRC")
    print(table1.to_string(index=False))
    print("\n[Table 2] Label coverage")
    print(table2.to_string(index=False))
    print(f"\n  [split limitation] {n_absent} reachable labels ({n_absent_serious} serious/"
          f"severe/fatal) have ZERO train positives under the {args.split} split -> untrainable "
          "by ANY arm; a split limitation, excluded from per-band columns, never a penalty.")
    print("\nTraining cost:")
    for n, c in costs.items():
        print(f"  {n}: {c['epochs_run']}ep {c['runtime_sec']}s {c.get('gpu_mem_mb','?')}MB "
              f"{c['n_out_labels']} labels gpu={c['gpu']}")
    print(f"\n[Table 1]->{RQ5/('rq5_full_headtohead'+sfx+'.csv')}  "
          f"[Table 2]->{RQ5/('rq5_full_label_coverage'+sfx+'.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
