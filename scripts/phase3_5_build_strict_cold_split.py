#!/usr/bin/env python
"""Phase 3.5 — build & audit a STRICT drug-disjoint cold split.

Strict cold: train/valid/test DRUG sets are disjoint; a pair is assigned to a
split only if BOTH its drugs are in that partition; every cross-partition pair is
withheld (counted, never silently used). Canonical Phase-2 label schema (5-band
from TRAIN freq; serious_rare = derived rare/extreme AND serious-severity).

NO deep training. NO paper edit. NO overwrite of Phase 2/2.5/3 artifacts. Selection
is FEASIBILITY-based and PREDECLARED below — never model performance.

Out -> artifacts/research/strict_cold_split/
"""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
PU = ROOT / "artifacts" / "research" / "product_universe"
LAY = ROOT / "artifacts" / "research" / "layers"
OUT = ROOT / "artifacts" / "research" / "strict_cold_split"

RATIOS = {"A_70_15_15": (.70, .15), "B_80_10_10": (.80, .10),
          "C_75_10_15": (.75, .10), "D_85_5_10": (.85, .05)}
MODES = ["label_blind_random", "product_degree_stratified"]
SEEDS = [42, 123, 456]
REACHABLE = 12503

# ---- PREDECLARED feasibility gate + selection (fixed BEFORE any result is seen) ----
GATE = {"min_test_pairs": 3000, "min_valid_pairs": 1000, "require_nongraph_in_train_and_test": True}
REPORT_ONLY = {"sr_test_evaluable_target": 100, "trainable_frac_of_reachable_target": 0.50}
# among GATE-passing candidates, choose canonical by: maximize serious_rare_test_evaluable,
# then trainable_label_count, then prefer product_degree_stratified, then lowest seed.
def selection_key(m):
    return (m["serious_rare_test_evaluable"], m["trainable_label_count"],
            1 if m["mode"] == "product_degree_stratified" else 0, -m["seed"])


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def band_vec(tf):
    b = np.full(len(tf), "absent_untrainable", dtype=object)
    b[tf >= 1] = "extreme"; b[tf >= 10] = "rare"; b[tf >= 50] = "mid"; b[tf >= 200] = "common"
    return b


def partition_drugs(drugs, mode, ratios, seed):
    """Return dict rxnorm_id -> {train,valid,test}. Disjoint drug sets."""
    ftr, fva = ratios
    rng = np.random.default_rng(seed)
    part = {}

    def assign(ids):
        ids = list(ids); rng.shuffle(ids)
        n = len(ids); ntr = int(round(n * ftr)); nva = int(round(n * fva))
        for k, d in enumerate(ids):
            part[d] = "train" if k < ntr else ("valid" if k < ntr + nva else "test")

    if mode == "label_blind_random":
        assign(drugs["rxnorm_id"].tolist())
    else:  # product_degree_stratified: stratify by product type (spreads non-graph across splits)
        for _, g in drugs.groupby("product_type"):
            assign(g["rxnorm_id"].tolist())
    return part


def evaluate(pairs, drugs, Y, sev_serious, ratios, mode, seed, want_frames=False):
    part = partition_drugs(drugs, mode, ratios, seed)
    p1 = pairs["ID1"].map(part).to_numpy()
    p2 = pairs["ID2"].map(part).to_numpy()
    same = p1 == p2
    psplit = np.where(same, p1, "cross_partition_withheld")
    rows = {s: np.where(psplit == s)[0] for s in ("train", "valid", "test")}
    tf = np.asarray(Y[rows["train"]].sum(0)).ravel().astype(int)
    vf = np.asarray(Y[rows["valid"]].sum(0)).ravel().astype(int)
    ef = np.asarray(Y[rows["test"]].sum(0)).ravel().astype(int)
    band = band_vec(tf)
    is_sr = np.isin(band, ["rare", "extreme"]) & sev_serious

    dpart = pd.Series(part)
    dtypes = drugs.set_index("rxnorm_id")["product_type"]
    hg = drugs.set_index("rxnorm_id")["has_valid_graph"]

    def split_drug_stats(s):
        ds = dpart[dpart == s].index
        return {"drugs": len(ds),
                "nongraph": int((~hg.reindex(ds).astype(bool)).sum()),
                "types": dtypes.reindex(ds).value_counts().to_dict()}

    sd = {s: split_drug_stats(s) for s in ("train", "valid", "test")}
    deg = drugs.set_index("rxnorm_id")["n_pair_rows"]

    def mean_deg(s):
        ds = dpart[dpart == s].index
        return round(float(deg.reindex(ds).mean()), 1) if len(ds) else 0.0

    n = len(pairs)
    npairs = {s: len(rows[s]) for s in ("train", "valid", "test")}
    nwith = int((psplit == "cross_partition_withheld").sum())

    def base_rate(s):
        r = rows[s]
        return float(Y[r].nnz / (len(r) * Y.shape[1])) if len(r) else 0.0

    m = {
        "ratio": [k for k, v in RATIOS.items() if v == ratios][0], "mode": mode, "seed": seed,
        "train_drugs": sd["train"]["drugs"], "valid_drugs": sd["valid"]["drugs"], "test_drugs": sd["test"]["drugs"],
        "train_pairs": npairs["train"], "valid_pairs": npairs["valid"], "test_pairs": npairs["test"],
        "cross_partition_withheld_pairs": nwith,
        "pct_pairs_retained": round(100 * (npairs["train"] + npairs["valid"] + npairs["test"]) / n, 2),
        "pct_pairs_withheld": round(100 * nwith / n, 2),
        "trainable_label_count": int((tf > 0).sum()),
        "test_evaluable_label_count": int((ef > 0).sum()),
        "trainable_frac_of_reachable": round((tf > 0).sum() / REACHABLE, 3),
        "serious_rare_trainable": int(is_sr.sum()),
        "serious_rare_test_evaluable": int((is_sr & (ef > 0)).sum()),
        "common": int((band == "common").sum()), "mid": int((band == "mid").sum()),
        "rare": int((band == "rare").sum()), "extreme": int((band == "extreme").sum()),
        "absent_untrainable": int((band == "absent_untrainable").sum()),
        "train_nongraph_drugs": sd["train"]["nongraph"], "test_nongraph_drugs": sd["test"]["nongraph"],
        "base_rate_train": round(base_rate("train"), 5), "base_rate_test": round(base_rate("test"), 5),
        "unobserved_rate_test": round(1 - base_rate("test"), 5),
        "train_mean_degree": mean_deg("train"), "valid_mean_degree": mean_deg("valid"),
        "test_mean_degree": mean_deg("test"),
    }
    # GATE
    m["nongraph_in_train_and_test"] = bool(sd["train"]["nongraph"] > 0 and sd["test"]["nongraph"] > 0)
    m["GATE_pass"] = bool(m["test_pairs"] >= GATE["min_test_pairs"] and
                          m["valid_pairs"] >= GATE["min_valid_pairs"] and
                          (m["nongraph_in_train_and_test"] or not GATE["require_nongraph_in_train_and_test"]))
    if want_frames:
        return m, part, psplit, tf, vf, ef, band, is_sr
    return m


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        dtype={"pair_id": str, "ID1": str, "ID2": str},
                        usecols=["pair_id", "ID1", "ID2", "has_graph1", "has_graph2", "fine1", "fine2"])
    drugs = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev_serious = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
    name_of = li["name"].to_numpy(); mid_of = li["meddra_id"].to_numpy()
    evid_of = li["evidence_status"].to_numpy()

    cands = []
    for rk, rv in RATIOS.items():
        for mode in MODES:
            for seed in SEEDS:
                cands.append(evaluate(pairs, drugs, Y, sev_serious, rv, mode, seed))
                print(f"  {rk} {mode} seed{seed}: test_pairs={cands[-1]['test_pairs']} "
                      f"sr_test={cands[-1]['serious_rare_test_evaluable']} GATE={cands[-1]['GATE_pass']} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    cdf = pd.DataFrame(cands)
    cdf.to_csv(OUT / "strict_cold_candidate_splits.csv", index=False)

    passing = [c for c in cands if c["GATE_pass"]]
    chosen = max(passing, key=selection_key) if passing else None
    # the HEADLINE benchmark is the repeated set (all gate-passing splits), not the single chosen one.
    sr_vals = [c["serious_rare_test_evaluable"] for c in passing]
    repeated = {"n_splits": len(passing),
                "splits": [{k: c[k] for k in ("ratio", "mode", "seed", "test_pairs",
                            "serious_rare_test_evaluable", "test_mean_degree")} for c in passing],
                "serious_rare_test_evaluable_range": [min(sr_vals), max(sr_vals)] if sr_vals else None,
                "note": "Phase-4+ cold CLAIM must be mean+/-CI across these gate-passing splits; the "
                        "chosen split is only a REFERENCE materialization for wiring (single-split "
                        "optimism: sr_test_evaluable swings 2x across seeds)."}

    manifest = {"date": "2026-06-26", "commit": commit(),
                "script": "scripts/phase3_5_build_strict_cold_split.py",
                "source_files": ["rq5_full_pairs_dataset.csv", "product_universe_table.csv",
                                 "rq5_full_labels.npz", "layers/layer_index.csv"],
                "ratios": list(RATIOS), "modes": MODES, "seeds": SEEDS,
                "gate": GATE, "report_only": REPORT_ONLY,
                "selection_rule": "max(serious_rare_test_evaluable, trainable_label_count, "
                                  "stratified, -seed) among GATE-passing; PREDECLARED",
                "n_candidates": len(cands), "n_gate_pass": len(passing),
                "reference_materialization_for_wiring": {k: chosen[k] for k in ("ratio", "mode", "seed")} if chosen else None,
                "repeated_eval_benchmark": repeated,
                "warnings": []}

    if chosen is None:
        manifest["warnings"].append("NO candidate passed the feasibility gate; strict cold underpowered.")
        (OUT / "strict_cold_manifest.json").write_text(json.dumps(manifest, indent=2))
        print("NO GATE-PASS candidate. See candidate CSV + manifest.")
        return 0

    # ---- materialize the canonical strict split ----
    m, part, psplit, tf, vf, ef, band, is_sr = evaluate(
        pairs, drugs, Y, sev_serious, RATIOS[chosen["ratio"]], chosen["mode"], chosen["seed"], want_frames=True)
    if m["serious_rare_test_evaluable"] < REPORT_ONLY["sr_test_evaluable_target"]:
        manifest["warnings"].append(
            f"serious_rare_test_evaluable={m['serious_rare_test_evaluable']} < target "
            f"{REPORT_ONLY['sr_test_evaluable_target']}: clinical-tail UNDERPOWERED (reported, not hidden).")
    if m["trainable_frac_of_reachable"] < REPORT_ONLY["trainable_frac_of_reachable_target"]:
        manifest["warnings"].append(
            f"trainable_frac_of_reachable={m['trainable_frac_of_reachable']} < 0.50: many labels untrainable.")

    g1 = pairs.has_graph1.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    g2 = pairs.has_graph2.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    split_df = pd.DataFrame({
        "pair_id": pairs.pair_id, "drug_1": pairs.ID1, "drug_2": pairs.ID2, "split": psplit,
        "type_1": pairs.fine1, "type_2": pairs.fine2,
        "has_graph_1": g1, "has_graph_2": g2,
        "non_graph_containing": ~(g1 & g2),
    })
    split_df.to_csv(OUT / "strict_cold_canonical_split.csv", index=False)

    dser = pd.Series(part, name="partition")
    drug_df = drugs[["rxnorm_id", "name", "product_type", "has_valid_graph", "n_pair_rows"]].copy()
    drug_df["partition"] = drug_df["rxnorm_id"].map(dser)
    drug_df = drug_df.rename(columns={"rxnorm_id": "drug_id", "n_pair_rows": "degree"})
    drug_df.to_csv(OUT / "strict_cold_drug_partitions.csv", index=False)

    lay = pd.DataFrame({
        "label_id": mid_of, "label_name": name_of, "col": li["col"].to_numpy(),
        "train_frequency": tf, "valid_frequency": vf, "test_frequency": ef,
        "full_frequency": tf + vf + ef, "frequency_band": band,
        "severity_heuristic": li["severity_heuristic"].to_numpy(), "evidence_status": evid_of,
        "is_serious_rare": is_sr,
        "is_serious_rare_trainable": is_sr & (tf > 0),
        "is_serious_rare_test_evaluable": is_sr & (ef > 0),
        "is_absent_untrainable": tf == 0,
    })
    lay.to_csv(OUT / "strict_cold_layer_index.csv", index=False)

    # ---- integrity verification (empirical, on the canonical) ----
    def dset(s):
        d = split_df[split_df.split == s]
        return set(d.drug_1) | set(d.drug_2)
    dtr, dva, dte = dset("train"), dset("valid"), dset("test")

    def canon(s):
        d = split_df[split_df.split == s]
        return set(frozenset((a, b)) for a, b in zip(d.drug_1, d.drug_2))
    ctr, cva, cte = canon("train"), canon("valid"), canon("test")
    integ = {
        "drug_overlap_train_test": len(dtr & dte), "drug_overlap_train_valid": len(dtr & dva),
        "drug_overlap_valid_test": len(dva & dte),
        "pair_overlap_train_test": len(ctr & cte), "pair_overlap_train_valid": len(ctr & cva),
        "pair_overlap_valid_test": len(cva & cte),
        "cross_partition_withheld_pairs": int((psplit == "cross_partition_withheld").sum()),
        "train_pairs_only_train_drugs": bool(split_df[split_df.split == "train"].drug_1.isin(dtr).all()
                                             and split_df[split_df.split == "train"].drug_2.isin(dtr).all()),
    }
    manifest["chosen_metrics"] = m
    manifest["integrity"] = integ
    (OUT / "strict_cold_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    print("\nCHOSEN:", chosen["ratio"], chosen["mode"], "seed", chosen["seed"])
    print("integrity:", json.dumps(integ))
    print("metrics:", json.dumps({k: m[k] for k in ("train_pairs", "valid_pairs", "test_pairs",
          "cross_partition_withheld_pairs", "pct_pairs_retained", "trainable_label_count",
          "test_evaluable_label_count", "serious_rare_test_evaluable", "serious_rare_trainable")}))
    print("warnings:", manifest["warnings"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
