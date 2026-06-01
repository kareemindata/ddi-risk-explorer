#!/usr/bin/env python
"""Stage 4 controlled modeling experiment — 4 arms x 5 seeds (representation effect).

A1 current-rep + ASL | A2 recovered-rep + ASL | A3 current-rep + 3B | A4 recovered-rep + 3B.

The ONLY variable between {current} and {recovered} arms is the drug GRAPH-EMBEDDING npz
(rq5_drug_graph_emb.npz vs rq5_drug_graph_emb_recovered.npz; has_graph derived from npz
presence). Architecture, ASL settings, 3B transfer schedule, split, label bands, and the
unified eval protocol are IDENTICAL to the committed multi-seed study — the training/eval
functions are imported verbatim from run_rq5_multiseed.py. No architecture change; the
is_multicomponent flag is NOT wired into the model (that would change in_dim); no electrolyte
ion-graph ablation; no biologic seq/target.

Primary paired contrasts: A2-A1 (recovered-current, ASL) and A4-A3 (recovered-current, 3B).

Run: python scripts/stage4_run_experiment.py --seeds 42 123 456 789 1000
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import build_drug_feature_tensors  # noqa: E402
import run_rq5_multiseed as MS  # noqa: E402  (reuse train/eval verbatim)

RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
CUR_NPZ = RQ5 / "rq5_drug_graph_emb.npz"
REC_NPZ = RQ5 / "rq5_drug_graph_emb_recovered.npz"
METRICS = MS.METRICS
THRESHOLDS = [0.001, 0.005, 0.01, 0.05]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1000])
    args = ap.parse_args()
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str, "pair_id": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})

    # two feature sets — identical EXCEPT graph_emb / has_graph
    feats_cur, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", CUR_NPZ, MS.CATS, device)
    feats_rec, _, _, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", REC_NPZ, MS.CATS, device)
    n_graph_cur = int(feats_cur["has_graph"].sum().item())
    n_graph_rec = int(feats_rec["has_graph"].sum().item())

    split = pairs["split"].to_numpy()
    tfreq = np.asarray(Y[np.where(split == "train")[0]].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tfreq[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]
    band_cols = {b: [] for b in MS.BANDS}
    for _, r in band_index.iterrows():
        b = r["band"] if r["band"] != "absent" else "extreme"; band_cols[b].append(int(r["col"]))
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]; te = np.where(split == "test")[0]
    n_drugs = len(id_vocab)
    sev = band_index["severity"].to_numpy(); bnd = band_index["band"].to_numpy()
    sr_mask = np.array([(s in ("serious", "severe", "fatal")) and (b in ("rare", "extreme")) for s, b in zip(sev, bnd)])
    bi = band_index[["meddra_id", "name", "band", "severity"]].reset_index(drop=True)

    ARMS = {"A1": ("current", "ASL"), "A2": ("recovered", "ASL"),
            "A3": ("current", "3B"), "A4": ("recovered", "3B")}
    feats_of = {"current": feats_cur, "recovered": feats_rec}
    raw = {a: {} for a in ARMS}; diags = {a: {} for a in ARMS}; ap_of = {a: {} for a in ARMS}
    t0 = time.time()
    for s in args.seeds:
        for arm, (rep, arch) in ARMS.items():
            f = feats_of[rep]
            if arch == "ASL":
                m, apa, dg = MS.train_eval_asl(s, f, d1, d2, Y, tr, va, te, band_index, n_drugs, n_tokens, device)
            else:
                m, apa, dg = MS.train_eval_3b(s, f, d1, d2, Y, tr, va, te, band_index, band_cols, n_drugs, n_tokens, device)
            raw[arm][s] = m; diags[arm][s] = dg; ap_of[arm][s] = apa
            bi.assign(ap=apa).to_csv(S4 / f"stage4_exp_perlabel_ap_{arm}_{s}.csv", index=False)
            MS.log.info("  %s (%s+%s) s=%d serious_rare=%.4f rare=%.4f common=%.4f macro=%.4f micro=%.4f exploded=%s",
                        arm, rep, arch, s, m["serious_rare_ap"], m["rare"], m["common"], m["macro_ap"], m["micro_ap"],
                        dg["loss"]["exploded"])
    (S4 / "stage4_exp_raw.json").write_text(json.dumps(raw, indent=2, default=str))

    # ---- run-level sanity ----
    sanity = {"n_runs": len(ARMS) * len(args.seeds), "flags": [], "per_run": {}}
    tp = set(); nl = set()
    for arm in ARMS:
        for s in args.seeds:
            d = diags[arm][s]; tag = f"{arm}/seed{s}"
            sanity["per_run"][tag] = {k: d[k] for k in ("loss", "prob_min", "prob_max", "prob_std",
                                                        "prob_nonfinite", "test_pos_count", "n_labels_total")}
            if d["loss"]["exploded"]:
                sanity["flags"].append(f"{tag}: loss explosion")
            if d["prob_nonfinite"]:
                sanity["flags"].append(f"{tag}: non-finite probs")
            if d["prob_std"] < 1e-6:
                sanity["flags"].append(f"{tag}: degenerate predictions")
            if not (0 < d["test_pos_rate"] < 1):
                sanity["flags"].append(f"{tag}: degenerate test labels")
            for k in ("macro_ap", "micro_ap"):
                if not np.isfinite(raw[arm][s][k]):
                    sanity["flags"].append(f"{tag}: non-finite {k}")
            tp.add(d["test_pos_count"]); nl.add(d["n_labels_total"])
            if not (S4 / f"stage4_exp_perlabel_ap_{arm}_{s}.csv").exists():
                sanity["flags"].append(f"{tag}: missing per-label AP file")
    sanity["all_runs_completed"] = all(s in raw[a] for a in ARMS for s in args.seeds)
    sanity["no_split_drift"] = len(tp) == 1
    sanity["no_label_band_drift"] = len(nl) == 1 and len(set(tuple(band_cols[b]) for b in MS.BANDS)) == len(MS.BANDS)
    sanity["graph_drugs"] = {"current": n_graph_cur, "recovered": n_graph_rec, "delta": n_graph_rec - n_graph_cur}
    sanity["clean"] = (not sanity["flags"]) and sanity["all_runs_completed"] and sanity["no_split_drift"] and sanity["no_label_band_drift"]
    (S4 / "stage4_exp_sanity.json").write_text(json.dumps(sanity, indent=2, default=str))

    # ---- Table 1: multi-seed summary mean +- 95% CI ----
    t1 = []
    for arm, (rep, arch) in ARMS.items():
        row = {"Model": arm, "Representation": rep, "Architecture": arch}
        for k in METRICS:
            m, h = MS.ci([raw[arm][s][k] for s in args.seeds])
            row[{"serious_rare_ap": "Serious-Rare", "macro_ap": "Macro", "micro_ap": "Micro",
                 "recall_at_k": "Recall@15", "precision_at_k": "Precision@15"}.get(k, k.capitalize())] = \
                f"{m:.4f}±{h:.4f}" if not np.isnan(h) else f"{m:.4f}"
        t1.append(row)
    pd.DataFrame(t1).to_csv(S4 / "stage4_exp_summary.csv", index=False)

    # ---- Table 2: paired representation deltas (A2-A1 ASL, A4-A3 3B) ----
    def paired(arm_rec, arm_cur, label):
        rows = []
        for k in METRICS:
            a = np.array([raw[arm_cur][s][k] for s in args.seeds], float)
            b = np.array([raw[arm_rec][s][k] for s in args.seeds], float)
            md, hd = MS.ci((b - a).tolist())
            if not np.isnan(hd) and abs(md) > hd:
                win = "recovered" if md > 0 else "current"
                interp = f"{win} better (CI excludes 0)"
            else:
                win = "unresolved"; interp = "CI overlaps 0 (null)"
            rows.append({"contrast": label, "Metric": k, "delta_mean": round(md, 4),
                         "CI_halfwidth": round(hd, 4) if not np.isnan(hd) else None,
                         "Winner": win, "Interpretation": interp})
        return rows
    t2 = paired("A2", "A1", "A2-A1 (ASL: recovered-current)") + paired("A4", "A3", "A4-A3 (3B: recovered-current)")
    pd.DataFrame(t2).to_csv(S4 / "stage4_exp_paired_deltas.csv", index=False)

    # ---- Table 3: seed-by-seed paired deltas (focus tail + micro + common) ----
    t3 = []
    for k in ["serious_rare_ap", "rare", "extreme", "micro_ap", "common"]:
        for s in args.seeds:
            ac, ar = raw["A1"][s][k], raw["A2"][s][k]
            bc, br = raw["A3"][s][k], raw["A4"][s][k]
            t3.append({"Metric": k, "Seed": s,
                       "ASL_current": round(ac, 4), "ASL_recovered": round(ar, 4), "ASL_delta": round(ar - ac, 4),
                       "3B_current": round(bc, 4), "3B_recovered": round(br, 4), "3B_delta": round(br - bc, 4)})
    pd.DataFrame(t3).to_csv(S4 / "stage4_exp_seed_by_seed.csv", index=False)

    # ---- Table 4: AP threshold counts (rare / extreme / serious-rare), mean-AP across seeds ----
    groups = {"rare": (bnd == "rare"), "extreme": (bnd == "extreme"), "serious_rare": sr_mask}
    t4 = []
    for arm in ARMS:
        mean_ap = np.nanmean(np.stack([ap_of[arm][s] for s in args.seeds]), axis=0)
        for gname, gmask in groups.items():
            g_ap = mean_ap[gmask]
            row = {"Model": arm, "Representation": ARMS[arm][0], "Architecture": ARMS[arm][1],
                   "group": gname, "n_labels": int(gmask.sum())}
            for t in THRESHOLDS:
                row[f"AP>{t}"] = int(np.nansum(g_ap > t))
            t4.append(row)
    pd.DataFrame(t4).to_csv(S4 / "stage4_exp_ap_thresholds.csv", index=False)

    print("\n" + "=" * 96)
    print(f" STAGE 4 EXPERIMENT — 4 arms x {len(args.seeds)} seeds (graph drugs: current={n_graph_cur} recovered={n_graph_rec})")
    print("=" * 96)
    print(f"[Sanity] clean={sanity['clean']} flags={sanity['flags'] or 'none'}")
    print("\n[Table 1] summary\n" + pd.DataFrame(t1).to_string(index=False))
    print("\n[Table 2] paired deltas\n" + pd.DataFrame(t2).to_string(index=False))
    print("\n[Table 4] AP thresholds\n" + pd.DataFrame(t4).to_string(index=False))
    print(f"\n  runtime: {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
