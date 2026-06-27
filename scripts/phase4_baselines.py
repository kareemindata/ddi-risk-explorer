#!/usr/bin/env python
"""Phase 4C — brutal baselines (NO deep training).

Computes no-skill / prior / popularity / representation baselines on the strict
drug-disjoint cold splits (repeated, gate-passing) + the semi-cold secondary, with
the full Phase-4A metric schema attached to every row. These establish the floors
every future deep model must beat.

Out -> artifacts/research/baselines/baseline_results.csv
       artifacts/research/baselines/_repeated_floor.json
"""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_5_build_strict_cold_split as B  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
PU = ROOT / "artifacts" / "research" / "product_universe"
LAY = ROOT / "artifacts" / "research" / "layers"
OUT = ROOT / "artifacts" / "research" / "baselines"

SCHEMA_CONST = dict(
    split_family="strict_drug_disjoint_cold", label_universe_name="full_no_drop_12725",
    target_semantics="observed_signal_vs_unobserved",
    positive_definition="O_ij_l==1 observed co-report",
    zero_definition="O_ij_l==0 UNOBSERVED (not negative)",
    product_scope="full_no_drop", graph_scope="all_modalities")


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        dtype={"pair_id": str, "ID1": str, "ID2": str},
                        usecols=["pair_id", "ID1", "ID2", "has_graph1", "has_graph2", "split"])
    drugs = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev_serious = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
    deg = drugs.set_index("rxnorm_id")["n_pair_rows"]
    pop = (np.log1p(pairs.ID1.map(deg).to_numpy()) + np.log1p(pairs.ID2.map(deg).to_numpy()))
    g1 = pairs.has_graph1.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    g2 = pairs.has_graph2.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    both_graph = (g1 & g2).astype(float)

    cand = pd.read_csv(OUT.parent / "strict_cold_split" / "strict_cold_candidate_splits.csv")
    gate = cand[cand.GATE_pass == True]  # noqa: E712

    def strict_rows(ratio, mode, seed):
        part = B.partition_drugs(drugs, mode, B.RATIOS[ratio], seed)
        p1 = pairs.ID1.map(part).to_numpy(); p2 = pairs.ID2.map(part).to_numpy()
        same = p1 == p2
        ps = np.where(same, p1, "x")
        return np.where(ps == "train")[0], np.where(ps == "test")[0]

    def semicold_rows():
        s = pairs["split"].to_numpy()
        return np.where(s == "train")[0], np.where(s == "test")[0]

    rows_out = []
    floor_macro = {"overall": [], "common": [], "serious_rare": []}

    def views(tf, ef):
        band = B.band_vec(tf)
        is_sr = np.isin(band, ["rare", "extreme"]) & sev_serious
        ev = ef > 0
        return {"overall": ev, "common": (band == "common") & ev, "serious_rare": is_sr & ev}

    def add(eid, model, evaluated_split, sid, mode, seed, view, cols_mask, metric, val, ntest, npos, note=""):
        nlab = int(cols_mask.sum())
        rows_out.append({
            "run_id": f"{eid}:{sid}:{view}:{metric}", "experiment_id": eid, "model_name": model,
            "arm_name": "baseline", **SCHEMA_CONST,
            "split_id": sid, "split_mode": mode, "split_seed": seed,
            "evaluated_split": evaluated_split, "subset": view,
            "frequency_band": "all" if view != "common" else "common",
            "severity_view": view, "evidence_view_if_available": "none",
            "denominator_label_count": nlab, "denominator_pair_count": int(ntest),
            "n_observed_positives": int(npos), "n_unobserved_entries": int(ntest * nlab - npos),
            "cold_status": ("strict_both_drugs_unseen" if "strict" in evaluated_split
                            else "semi_cold_at_least_one_unseen"),
            "metric_name": metric, "metric_value": round(float(val), 6),
            "seed": seed, "ci_low": "", "ci_high": "", "notes": note})

    def run_split(eid, evaluated_split, sid, mode, seed, tr, te, heavy):
        tf = np.asarray(Y[tr].sum(0)).ravel().astype(int)
        ef = np.asarray(Y[te].sum(0)).ravel().astype(int)
        Yte_dense = Y[te].toarray().astype(np.int8)             # densify ONCE (CSR col-slice is O(nnz))
        vmask = views(tf, ef)
        pop_train = pop_full = graph_sc = None
        if heavy:                                                # TRAIN-ONLY popularity (clean, per split)
            from collections import Counter
            s_tr = pairs.iloc[tr]
            td = Counter(); td.update(s_tr.ID1.values); td.update(s_tr.ID2.values)
            d1t, d2t = pairs.ID1.values[te], pairs.ID2.values[te]
            pop_train = (np.log1p(np.array([td.get(x, 0) for x in d1t], dtype=float)) +
                         np.log1p(np.array([td.get(x, 0) for x in d2t], dtype=float)))
            pop_full = pop[te]; graph_sc = both_graph[te]        # pop_full = LEAKY (test-inclusive degree)
        for view, cm in vmask.items():
            cols = np.where(cm)[0]
            if len(cols) == 0:
                continue
            sub = Yte_dense[:, cols]                            # (n_test, n_view_labels) fast numpy index
            npos = int(sub.sum()); ntest = sub.shape[0]
            base = npos / (ntest * len(cols))
            # no-skill floor: macro-AP == mean per-label base rate; micro-AP == pooled base rate
            macro_floor = float((sub.sum(0) / ntest).mean())
            add(eid, "no_skill_floor", evaluated_split, sid, mode, seed, view, cm, "macro_ap_floor", macro_floor, ntest, npos)
            add(eid, "no_skill_floor", evaluated_split, sid, mode, seed, view, cm, "micro_ap_floor", base, ntest, npos)
            if view in floor_macro and eid == "strict_repeated":   # 12 strict splits only
                floor_macro[view].append(macro_floor)
            if heavy:
                for name, score, lk in (
                        ("drug_popularity_train_only", pop_train, "clean_train_only_predictive"),
                        ("drug_popularity_full_universe_audit", pop_full, "LEAKY_test_inclusive_degree_AUDIT_ONLY"),
                        ("graph_availability", graph_sc, "clean_representation_flag")):
                    idx = [j for j in range(len(cols)) if sub[:, j].any()]
                    if not idx:
                        continue
                    aps = np.array([average_precision_score(sub[:, j], score) for j in idx])
                    brs = np.array([sub[:, j].mean() for j in idx])     # each label's own floor
                    add(eid, name, evaluated_split, sid, mode, seed, view, cm, "macro_ap",
                        float(aps.mean()), ntest, npos, note=lk)
                    if view == "serious_rare":
                        add(eid, name, evaluated_split, sid, mode, seed, view, cm, "median_ap",
                            float(np.median(aps)), ntest, npos, note=lk)
                        add(eid, name, evaluated_split, sid, mode, seed, view, cm,
                            "frac_labels_beat_own_floor", float((aps > brs).mean()), ntest, npos, note=lk)

    # repeated strict floor over all 12 gate-passing; heavy baselines on reference + 1 stratified
    for r in gate.itertuples():
        sid = f"{r.ratio}|{r.mode}|s{r.seed}"
        es = "strict_drug_disjoint_cold_random" if r.mode == "label_blind_random" else \
             "strict_drug_disjoint_cold_product_stratified"
        tr, te = strict_rows(r.ratio, r.mode, r.seed)
        heavy = (r.ratio == "A_70_15_15" and r.seed == 123) or \
                (r.ratio == "A_70_15_15" and r.mode == "product_degree_stratified" and r.seed == 42)
        run_split("strict_repeated", es, sid, r.mode, int(r.seed), tr, te, heavy)
        print(f"  {sid} done ({time.time()-t0:.0f}s)", flush=True)

    # semi-cold secondary
    tr, te = semicold_rows()
    run_split("semicold_secondary", "semi_cold_at_least_one_unseen_pair_disjoint",
              "semicold|cold|s_fixed", "semicold", -1, tr, te, True)

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "baseline_results.csv", index=False)

    def ci(v):
        v = np.array(v); n = len(v)
        if n < 2:
            return [round(float(v.mean()), 6)] * 2 if n else [0, 0]
        m, s = v.mean(), v.std(ddof=1)
        h = 1.96 * s / np.sqrt(n)
        return [round(float(m - h), 6), round(float(m + h), 6)]

    rep = {"_provenance": {"date": "2026-06-26", "commit": commit(), "script": "scripts/phase4_baselines.py"},
           "repeated_strict_cold_no_skill_floor_macro_ap (mean over 12 gate-passing splits)": {
               v: {"mean": round(float(np.mean(floor_macro[v])), 6),
                   "ci95": ci(floor_macro[v]), "n_splits": len(floor_macro[v])}
               for v in floor_macro},
           "note": "no_skill floor = the macro-AP a random/prevalence baseline achieves; every future "
                   "deep model MUST beat this. Reported mean+/-CI across the 12 strict splits."}
    (OUT / "_repeated_floor.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["repeated_strict_cold_no_skill_floor_macro_ap (mean over 12 gate-passing splits)"], indent=2))
    print(f"wrote {len(df)} baseline rows ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
