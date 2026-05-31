#!/usr/bin/env python
"""Stage 3A — frequency-stratified PARALLEL heads with ASL (full-data multi-modal).

Main system: all 211,989 pairs, no drop, shared multi-modal representation
(graph + id + name + category + modality flags). Instead of one head over all
labels, PARALLEL band heads (common/mid/rare/extreme) each read the SAME shared
pair representation and train with ASL on their own band's columns. This is
decoupling, NOT a sequential cascade. Graph-only remains an ablation elsewhere.

Key question: does stratified parallel-head modeling improve rare/extreme/
serious-rare detection beyond the Stage 2 ASL full-hybrid baseline (arm E) WITHOUT
collapsing common-label performance?

Reports common/mid/rare/extreme + serious-rare + macro/micro AUPRC, Recall@15,
Precision@15, per-label AP, #rare labels above AP thresholds, stability notes,
and a side-by-side vs the Stage 2 ASL baseline. Cold-drug split (primary).

Run:
    python scripts/run_rq5_stage3a.py
"""
from __future__ import annotations
import json, logging, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, SEVERITY_WEIGHTS, band_of  # noqa: E402
from src.ddi_risk_explorer.research import losses as L, metrics as M  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    StratifiedMultiModalModel, build_drug_feature_tensors)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_stage3a")
RQ5 = ROOT / "artifacts" / "research" / "rq5"
CATEGORIES = ["small_molecule", "small_molecule_unmapped", "inorganic",
              "biologic", "vaccine", "combination", "other_nongraph"]
BATCH, MAX_EPOCHS, PATIENCE, TOPK = 4096, 40, 5, 15
BAND_ORDER = ["common", "mid", "rare", "extreme"]


def evaluate(prob, Yte, band_index, cols_order):
    local = band_index.set_index("col")
    bands = [local.loc[c, "band"] if local.loc[c, "band"] != "absent" else "extreme"
             for c in cols_order]
    sev = [local.loc[c, "severity"] for c in cols_order]
    names = [local.loc[c, "name"] for c in cols_order]
    meddra = [local.loc[c, "meddra_id"] for c in cols_order]
    tf = [int(local.loc[c, "train_freq"]) for c in cols_order]
    sev_w = np.array([SEVERITY_WEIGHTS[s] for s in sev], float)
    overall = M.macro_micro(Yte, prob)
    per_band = M.per_band_metrics(Yte, prob, bands)
    prk = M.precision_recall_at_k(Yte, prob, k=TOPK)
    sm = M.severity_weighted_metrics(Yte, prob, sev_w, k=TOPK)
    pl = M.per_label_metrics(Yte, prob); ap = pl["ap"]
    sr = np.array([(s in ("serious", "severe", "fatal")) and (b in ("rare", "extreme"))
                   for s, b in zip(sev, bands)])
    sr_ap = float(np.nanmean(ap[sr])) if sr.any() else float("nan")
    rare = np.array([b in ("rare", "extreme") for b in bands])
    rap = ap[rare]; rap = rap[~np.isnan(rap)]
    perlabel = pd.DataFrame({"meddra_id": meddra, "name": names, "band": bands,
                             "severity": sev, "train_freq": tf,
                             "n_test_pos": np.asarray(Yte.sum(0)).ravel().astype(int),
                             "ap": ap})
    return {
        "common": per_band.get("common", {}).get("macro_ap"),
        "mid": per_band.get("mid", {}).get("macro_ap"),
        "rare": per_band.get("rare", {}).get("macro_ap"),
        "extreme": per_band.get("extreme", {}).get("macro_ap"),
        "serious_rare_ap": sr_ap, "macro_ap": overall["macro_ap"], "micro_ap": overall["micro_ap"],
        "recall_at_k": prk["recall_at_k"], "precision_at_k": prk["precision_at_k"],
        **{f"rare_AP>{t}": int((rap > t).sum()) for t in (0.05, 0.10, 0.20)},
    }, perlabel


def main() -> int:
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())
    torch.manual_seed(42); np.random.seed(42)

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        dtype={"pair_id": str, "ID1": str, "ID2": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json",
        RQ5 / "rq5_drug_graph_emb.npz", CATEGORIES, device)

    split = pairs["split"].to_numpy()
    # bands by cold-train prevalence (recomputed, never copied)
    train_rows = np.where(split == "train")[0]
    tf = np.asarray(Y[train_rows].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tf[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]

    # band -> columns (route absent->extreme so every label is covered)
    band_cols = {b: [] for b in BAND_ORDER}
    for _, r in band_index.iterrows():
        b = r["band"] if r["band"] != "absent" else "extreme"
        band_cols[b].append(int(r["col"]))
    cols_order = [c for b in BAND_ORDER for c in band_cols[b]]   # head-grouped order
    log.info("band sizes: %s", {b: len(c) for b, c in band_cols.items()})

    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]; te = np.where(split == "test")[0]

    model = StratifiedMultiModalModel(
        n_drugs=len(id_vocab), n_tokens=n_tokens, n_categories=len(CATEGORIES),
        band_cols=band_cols, total_labels=Y.shape[1]).to(device)
    crit = L.AsymmetricLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    log.info("StratifiedMultiModal params: %d | heads: %s",
             sum(p.numel() for p in model.parameters()), list(model.heads))

    def batch_loss(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx
        tot, nb = 0.0, 0
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]; jt = torch.tensor(j, device=device)
            band_logits = model.forward_bands(feats, d1[jt], d2[jt])
            loss = 0.0
            for band, logit in band_logits.items():
                cols = band_cols[band]
                yb = torch.tensor(Y[j][:, cols].toarray(), dtype=torch.float32, device=device)
                loss = loss + crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        return tot / max(nb, 1)

    t0 = time.time(); best, best_state, bad, ep_run = float("inf"), None, 0, 0
    for ep in range(MAX_EPOCHS):
        batch_loss(tr, True)
        with torch.no_grad():
            vl = batch_loss(va, False)
        ep_run = ep + 1
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        log.info("  ep %d val_loss=%.5f%s", ep + 1, vl, " *" if bad == 0 else "")
    if best_state:
        model.load_state_dict(best_state)
    runtime = time.time() - t0

    # inference: full logits, reordered to cols_order for banded eval
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), BATCH):
            j = te[i:i + BATCH]; jt = torch.tensor(j, device=device)
            full = torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy()
            probs.append(full[:, cols_order])
    prob = np.concatenate(probs)
    Yte = Y[te][:, cols_order].toarray().astype(np.float32)
    metrics, perlabel = evaluate(prob, Yte, band_index, cols_order)
    if torch.cuda.is_available():
        metrics["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    metrics["runtime_sec"] = round(runtime, 1); metrics["epochs_run"] = ep_run
    perlabel.sort_values("ap", ascending=False).to_csv(
        RQ5 / "rq5_stage3a_perlabel_ap.csv", index=False)

    # stability
    base = json.loads((RQ5 / "rq5_full_metrics.json").read_text())["results"]["E_fulldata_hybrid_asl"]
    issues = []
    if metrics["micro_ap"] < 0.6 * base["micro_ap"]:
        issues.append(f"micro collapse {metrics['micro_ap']:.3f} vs ASL {base['micro_ap']:.3f}")
    if metrics["common"] is not None and metrics["common"] < 0.6 * base["per_band_ap"]["common"]:
        issues.append("common collapse")
    if any(metrics[b] is not None and np.isnan(metrics[b]) for b in BAND_ORDER):
        issues.append("NaN band metric")
    stability = "stable" if not issues else "; ".join(issues)

    out = {"stage": "3A stratified parallel heads + ASL", "split": "cold",
           "metrics": metrics, "stability": stability,
           "baseline_stage2_asl": {
               "common": base["per_band_ap"].get("common"), "mid": base["per_band_ap"].get("mid"),
               "rare": base["per_band_ap"].get("rare"), "extreme": base["per_band_ap"].get("extreme"),
               "serious_rare_ap": base["serious_rare_ap"], "macro_ap": base["macro_ap"],
               "micro_ap": base["micro_ap"], "recall_at_k": base["recall_at_k"],
               "precision_at_k": base["precision_at_k"]}}
    (RQ5 / "rq5_stage3a_metrics.json").write_text(json.dumps(out, indent=2, default=str))

    # comparison table
    b = out["baseline_stage2_asl"]
    rows = [{"Model": "E Stage2 ASL (single head)", **{k: f"{b[k]:.4f}" for k in
             ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap", "micro_ap",
              "recall_at_k", "precision_at_k"]}},
            {"Model": "Stage3A stratified+ASL", **{k: (f"{metrics[k]:.4f}" if metrics[k] is not None else "n/a")
             for k in ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap", "micro_ap",
                       "recall_at_k", "precision_at_k"]}}]
    cmp = pd.DataFrame(rows); cmp.to_csv(RQ5 / "rq5_stage3a_vs_stage2.csv", index=False)

    print("\n" + "=" * 100)
    print(" STAGE 3A — STRATIFIED PARALLEL HEADS + ASL vs STAGE 2 ASL BASELINE (cold-drug)")
    print("=" * 100)
    print(cmp.to_string(index=False))
    def delta(k):
        m = metrics[k]; bb = b[k]
        return None if m is None else round(m - bb, 4)
    print("\nDeltas (Stage3A - Stage2 ASL):")
    for k in ["serious_rare_ap", "rare", "extreme", "mid", "common", "macro_ap", "micro_ap",
              "recall_at_k", "precision_at_k"]:
        d = delta(k); print(f"  {k:16s}: {'+' if d and d>0 else ''}{d}")
    print(f"\n  rare-labels AP>0.05/0.10/0.20: {metrics['rare_AP>0.05']}/{metrics['rare_AP>0.1']}/{metrics['rare_AP>0.2']}")
    print(f"  stability: {stability}")
    print(f"  cost: {ep_run}ep {runtime:.0f}s {metrics.get('gpu_mem_mb','?')}MB")
    print(f"\n[artifacts] rq5_stage3a_metrics.json, rq5_stage3a_vs_stage2.csv, rq5_stage3a_perlabel_ap.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
