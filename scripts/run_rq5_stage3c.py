#!/usr/bin/env python
"""Stage 3C — TRANSFER-INITIALIZED frequency-stratified parallel heads (ASL).

Same full-data multi-modal system + parallel band heads as 3A (no cascade, no
pair drop, graph-only stays ablation). The difference is initialization:

  Phase 1: train all heads jointly (the COMMON head, with abundant signal, learns
           a good shared-trunk representation; rare/extreme heads flounder).
  Transfer: warm-start mid/rare/extreme head TRUNKS from the trained common head
           (warm_start_band). The band-specific final classifier is NOT copied
           (different output sizes -> structurally impossible) and its bias is
           zeroed -> the common head's label-frequency bias CANNOT leak into rare
           predictions; only the useful trunk representation transfers.
  Phase 2: continue training all heads with ASL -> starved heads now start from a
           good representation instead of noise.

Compares against Stage 2 single-head ASL (E) AND Stage 3A stratified-from-scratch.

Run: python scripts/run_rq5_stage3c.py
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
    SemanticStratifiedModel, build_drug_feature_tensors)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_stage3c")
RQ5 = ROOT / "artifacts" / "research" / "rq5"
CATEGORIES = ["small_molecule", "small_molecule_unmapped", "inorganic",
              "biologic", "vaccine", "combination", "other_nongraph"]
BATCH, TOPK = 4096, 15
P1_MAX, P1_PAT, P2_MAX, P2_PAT = 15, 4, 30, 5
BAND_ORDER = ["common", "mid", "rare", "extreme"]


def evaluate(prob, Yte, band_index, cols_order):
    local = band_index.set_index("col")
    bands = [local.loc[c, "band"] if local.loc[c, "band"] != "absent" else "extreme" for c in cols_order]
    sev = [local.loc[c, "severity"] for c in cols_order]
    names = [local.loc[c, "name"] for c in cols_order]; meddra = [local.loc[c, "meddra_id"] for c in cols_order]
    tf = [int(local.loc[c, "train_freq"]) for c in cols_order]
    sev_w = np.array([SEVERITY_WEIGHTS[s] for s in sev], float)
    overall = M.macro_micro(Yte, prob); per_band = M.per_band_metrics(Yte, prob, bands)
    prk = M.precision_recall_at_k(Yte, prob, k=TOPK); pl = M.per_label_metrics(Yte, prob); ap = pl["ap"]
    sr = np.array([(s in ("serious", "severe", "fatal")) and (b in ("rare", "extreme")) for s, b in zip(sev, bands)])
    sr_ap = float(np.nanmean(ap[sr])) if sr.any() else float("nan")
    perlabel = pd.DataFrame({"meddra_id": meddra, "name": names, "band": bands, "severity": sev,
                             "train_freq": tf, "n_test_pos": np.asarray(Yte.sum(0)).ravel().astype(int), "ap": ap})
    return {"common": per_band.get("common", {}).get("macro_ap"), "mid": per_band.get("mid", {}).get("macro_ap"),
            "rare": per_band.get("rare", {}).get("macro_ap"), "extreme": per_band.get("extreme", {}).get("macro_ap"),
            "serious_rare_ap": sr_ap, "macro_ap": overall["macro_ap"], "micro_ap": overall["micro_ap"],
            "recall_at_k": prk["recall_at_k"], "precision_at_k": prk["precision_at_k"]}, perlabel


def main() -> int:
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"pair_id": str, "ID1": str, "ID2": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str}); id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", RQ5 / "rq5_drug_graph_emb.npz", CATEGORIES, device)
    split = pairs["split"].to_numpy()
    train_rows = np.where(split == "train")[0]
    tf = np.asarray(Y[train_rows].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tf[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]
    band_cols = {b: [] for b in BAND_ORDER}
    for _, r in band_index.iterrows():
        b = r["band"] if r["band"] != "absent" else "extreme"; band_cols[b].append(int(r["col"]))
    cols_order = [c for b in BAND_ORDER for c in band_cols[b]]
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]; te = np.where(split == "test")[0]

    z = np.load(RQ5 / "rq5_label_semantic_emb.npz", allow_pickle=True)
    Esem = z["emb"]                       # row order == column order (band_index by col)
    assert Esem.shape[0] == Y.shape[1], "semantic emb / label count mismatch"
    label_emb = {i: Esem[i] for i in range(Esem.shape[0])}
    model = SemanticStratifiedModel(len(id_vocab), n_tokens, len(CATEGORIES), band_cols,
                                    Y.shape[1], label_emb).to(device)
    crit = L.AsymmetricLoss(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx; tot, nb = 0.0, 0
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]; jt = torch.tensor(j, device=device)
            bl = model.forward_bands(feats, d1[jt], d2[jt]); loss = 0.0
            for band, logit in bl.items():
                yb = torch.tensor(Y[j][:, band_cols[band]].toarray(), dtype=torch.float32, device=device)
                loss = loss + crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        return tot / max(nb, 1)

    def run_phase(maxep, patience, tag):
        best, best_state, bad, run = float("inf"), None, 0, 0
        for ep in range(maxep):
            epoch(tr, True)
            with torch.no_grad():
                vl = epoch(va, False)
            run = ep + 1
            if vl < best - 1e-5:
                best, best_state, bad = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
            log.info("  [%s] ep %d val_loss=%.5f%s", tag, ep + 1, vl, " *" if bad == 0 else "")
        if best_state:
            model.load_state_dict(best_state)
        return run

    t0 = time.time()
    log.info("=== Phase 1: joint training (learn common-head trunk) ===")
    p1 = run_phase(P1_MAX, P1_PAT, "P1")
    # snapshot rare-head final classifier weight BEFORE transfer (bias-leak guard).
    # In the semantic model the per-label final classifier lives in `finals`.
    pre_rare_final = model.finals["rare"].weight.detach().clone()
    pre_rare_trunk = model.trunks["rare"][0].weight.detach().clone()
    log.info("=== Transfer: warm-start mid/rare/extreme TRUNKS from common head ===")
    for b in ["mid", "rare", "extreme"]:
        model.warm_start_band("common", b)
    post_rare_final = model.finals["rare"].weight.detach().clone()
    post_rare_trunk = model.trunks["rare"][0].weight.detach().clone()
    final_unchanged = bool(torch.equal(pre_rare_final, post_rare_final))   # final NOT copied
    trunk_changed = not bool(torch.equal(pre_rare_trunk, post_rare_trunk))  # trunk WAS transferred
    log.info("transfer check: final_unchanged=%s trunk_changed=%s", final_unchanged, trunk_changed)
    log.info("=== Phase 2: retrain all heads from transferred init ===")
    p2 = run_phase(P2_MAX, P2_PAT, "P2")
    runtime = time.time() - t0

    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te), BATCH):
            j = te[i:i + BATCH]; jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy()[:, cols_order])
    prob = np.concatenate(probs); Yte = Y[te][:, cols_order].toarray().astype(np.float32)
    met, perlabel = evaluate(prob, Yte, band_index, cols_order)
    if torch.cuda.is_available():
        met["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    met["runtime_sec"] = round(runtime, 1); met["epochs_p1"] = p1; met["epochs_p2"] = p2
    perlabel.sort_values("ap", ascending=False).to_csv(RQ5 / "rq5_stage3c_perlabel_ap.csv", index=False)

    asl = json.loads((RQ5 / "rq5_full_metrics.json").read_text())["results"]["E_fulldata_hybrid_asl"]
    s3b = json.loads((RQ5 / "rq5_stage3b_metrics.json").read_text())["metrics"]
    base_asl = {"common": asl["per_band_ap"].get("common"), "mid": asl["per_band_ap"].get("mid"),
                "rare": asl["per_band_ap"].get("rare"), "extreme": asl["per_band_ap"].get("extreme"),
                "serious_rare_ap": asl["serious_rare_ap"], "macro_ap": asl["macro_ap"], "micro_ap": asl["micro_ap"],
                "recall_at_k": asl["recall_at_k"], "precision_at_k": asl["precision_at_k"]}

    # sanity (incl semantic-specific checks)
    issues = []
    if met["micro_ap"] < 0.6 * base_asl["micro_ap"]:
        issues.append("micro collapse")
    if met["common"] is not None and met["common"] < 0.6 * base_asl["common"]:
        issues.append("common collapse")
    if any(met[b] is not None and np.isnan(met[b]) for b in BAND_ORDER):
        issues.append("NaN band")
    # "semantics only helps common, not serious-rare": flag if common up but s-rare not
    if (met["common"] - s3b["common"]) > 0.002 and (met["serious_rare_ap"] - s3b["serious_rare_ap"]) <= 0:
        issues.append("semantics helps common but NOT serious-rare")
    biasleak = "PASS: final rare classifier NOT copied from common trunk-transfer" if final_unchanged \
        else "FLAG: rare final layer changed by transfer (unexpected)"
    sem_scale = float(model.sem_scale.detach().cpu())
    stability = "stable" if not issues else "; ".join(issues)

    out = {"stage": "3C transfer-init stratified heads + ASL + label semantics", "split": "cold",
           "metrics": met, "stability": stability, "bias_leak_check": biasleak,
           "learned_sem_scale": round(sem_scale, 4),
           "semantic_source": "MedDRA names -> char n-gram TF-IDF -> LSA (lexical only)",
           "baseline_stage2_asl": base_asl, "baseline_stage3b_transfer": {k: s3b.get(k) for k in base_asl}}
    (RQ5 / "rq5_stage3c_metrics.json").write_text(json.dumps(out, indent=2, default=str))

    keys = ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k"]
    rows = []
    for name, d in [("E Stage2 ASL (single head)", base_asl),
                    ("Stage3B stratified TRANSFER", s3b),
                    ("Stage3C TRANSFER + SEMANTICS", met)]:
        rows.append({"Model": name, **{k: (f"{d[k]:.4f}" if d.get(k) is not None else "n/a") for k in keys}})
    cmp = pd.DataFrame(rows); cmp.to_csv(RQ5 / "rq5_stage3c_3way.csv", index=False)

    print("\n" + "=" * 110)
    print(" STAGE 3C — TRANSFER-INIT + LABEL SEMANTICS vs Stage2 ASL vs Stage3B transfer (cold-drug)")
    print("=" * 110)
    print(cmp.to_string(index=False))
    print(f"\n  learned semantic mix-weight (sem_scale): {sem_scale:.4f}")
    print("\nDelta (Stage3C - baselines):")
    for k in ["serious_rare_ap", "rare", "extreme", "mid", "common", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k"]:
        dv_asl = met[k] - base_asl[k] if (met[k] is not None and base_asl[k] is not None) else None
        dv_s3b = met[k] - s3b[k] if (met[k] is not None and s3b.get(k) is not None) else None
        print(f"  {k:16s}: vs ASL {('+' if dv_asl and dv_asl>0 else '')}{round(dv_asl,4) if dv_asl is not None else None:}  | vs 3B {('+' if dv_s3b and dv_s3b>0 else '')}{round(dv_s3b,4) if dv_s3b is not None else None}")
    print(f"\n  bias-leak check: {biasleak}")
    print(f"  stability: {stability}")
    print(f"  cost: P1={p1}ep P2={p2}ep {runtime:.0f}s {met.get('gpu_mem_mb','?')}MB")
    print("\n[artifacts] rq5_stage3c_metrics.json, rq5_stage3c_3way.csv, rq5_stage3c_perlabel_ap.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
