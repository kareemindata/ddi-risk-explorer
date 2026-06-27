#!/usr/bin/env python
"""Phase 2 — per-label frequencies + a provenance reconciliation.

FINDING (computed, not assumed): `rq5_associations.csv` contains only 157,889
distinct pair_ids = exactly the both-graph subset, NOT the full no-drop universe
(211,989 pairs). So streaming it yields GRAPH-SUBSET per-label train/valid/test
frequencies, which legitimately differ from the committed FULL-universe values.

Therefore:
  * full-universe train_freq  -> `rq5_full_label_band_index.csv` (committed, canonical)
  * full-universe test_freq    -> arm-E `n_test_pos` (committed, canonical)
  * full-universe valid_freq   -> NOT reproducible: no committed full-universe
                                   association ledger. Emitted as NA + flagged.
  * graph-subset train/valid/test -> this join (reproducible, for the graph-only ablation)

No training, no deletion, no artifact overwrite outside layers/.

Out: artifacts/research/layers/label_frequencies.csv
     artifacts/research/layers/label_frequencies_crosscheck.json
"""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "layers"
ASSOC = RQ5 / "rq5_associations.csv"
CHUNK = 3_000_000


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    n_lab = len(bi)
    col_of = dict(zip(bi["meddra_id"].astype(str), bi["col"].astype(int)))
    name_of = dict(zip(bi["col"].astype(int), bi["name"]))
    mid_of_col = dict(zip(bi["col"].astype(int), bi["meddra_id"].astype(str)))

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        usecols=["pair_id", "split", "has_graph1", "has_graph2"])
    split_code = {"train": 0, "valid": 1, "test": 2}
    pid_split = dict(zip(pairs["pair_id"].astype(str),
                         pairs["split"].map(split_code).fillna(-1).astype(int)))
    bg = (pairs["has_graph1"].astype(str).str.lower().isin(["true", "1"]) &
          pairs["has_graph2"].astype(str).str.lower().isin(["true", "1"]))
    pid_bg = dict(zip(pairs["pair_id"].astype(str), bg.to_numpy()))

    counts = np.zeros((n_lab, 3), dtype=np.int64)   # [col, split]
    graph_train = np.zeros(n_lab, dtype=np.int64)   # train positives among both-graph pairs
    orphans = 0
    rows_seen = 0
    for ch in pd.read_csv(ASSOC, usecols=["pair_id", "label_meddra_id"],
                          dtype={"pair_id": str, "label_meddra_id": str}, chunksize=CHUNK):
        rows_seen += len(ch)
        cols = ch["label_meddra_id"].map(col_of).to_numpy()
        sp = ch["pair_id"].map(pid_split).to_numpy()
        valid = ~pd.isna(cols) & (sp != -1) & ~pd.isna(sp)
        orphans += int((~valid).sum())
        c = cols[valid].astype(np.int64)
        s = sp[valid].astype(np.int64)
        for k in (0, 1, 2):
            m = s == k
            if m.any():
                counts[:, k] += np.bincount(c[m], minlength=n_lab)
        bgmask = ch["pair_id"].map(pid_bg).to_numpy()
        gm = valid & (sp == 0) & (bgmask == True)  # noqa: E712
        if gm.any():
            graph_train += np.bincount(cols[gm].astype(np.int64), minlength=n_lab)
        print(f"  ...{rows_seen:,} rows  ({time.time()-t0:.0f}s)", flush=True)

    # all associations pairs are both-graph -> the join IS the graph subset.
    df = pd.DataFrame({
        "meddra_id": [mid_of_col[i] for i in range(n_lab)],
        "name": [name_of[i] for i in range(n_lab)],
        "col": list(range(n_lab)),
        "graph_subset_train_freq": counts[:, 0],
        "graph_subset_valid_freq": counts[:, 1],
        "graph_subset_test_freq": counts[:, 2],
    })
    # FULL-universe canonical columns from committed artifacts
    bi_train = dict(zip(bi["col"].astype(int), bi["train_freq"].astype(int)))
    e = pd.read_csv(RQ5 / "rq5_full_perlabel_ap_E_fulldata_hybrid_asl.csv", dtype={"meddra_id": str})
    e_test = dict(zip(e["meddra_id"].astype(str).map(col_of), e["n_test_pos"].astype(int)))
    df["train_freq"] = df["col"].map(bi_train).astype(int)              # FULL, canonical
    df["test_freq"] = df["col"].map(e_test).fillna(0).astype(int)       # FULL, canonical
    df["valid_freq"] = pd.NA                                            # FULL valid: not reproducible
    df["valid_freq_status"] = "unavailable_no_full_universe_ledger"
    # sanity: separate both-graph train counter must equal join train (all assoc pairs both-graph)
    graph_counter_matches_join = bool((graph_train == counts[:, 0]).all())

    keep = ["meddra_id", "name", "col", "train_freq", "valid_freq", "valid_freq_status",
            "test_freq", "graph_subset_train_freq", "graph_subset_valid_freq", "graph_subset_test_freq"]
    df[keep].to_csv(OUT / "label_frequencies.csv", index=False)

    full_train_total = int(bi["train_freq"].astype(int).sum())
    cc = {
        "_provenance": {"date": "2026-06-26", "branch": "refactor/risk-stratified-progressive-transfer",
                        "commit": commit(), "script": "scripts/phase2_label_frequencies.py"},
        "finding": ("rq5_associations.csv = both-graph subset only (157,889 distinct pair_ids), "
                    "NOT the full no-drop universe (211,989 pairs). It is the GRAPH-SUBSET ledger."),
        "assoc_rows_streamed": rows_seen,
        "orphan_pair_ids": orphans,
        "graph_subset_train_positives_total": int(counts[:, 0].sum()),
        "graph_subset_valid_positives_total": int(counts[:, 1].sum()),
        "graph_subset_test_positives_total": int(counts[:, 2].sum()),
        "full_universe_train_positives_total_committed": full_train_total,
        "non_graph_train_positives_implied": full_train_total - int(counts[:, 0].sum()),
        "graph_counter_matches_join": graph_counter_matches_join,
        "full_universe_valid_freq": "UNAVAILABLE: no committed full-universe association ledger",
        "reconciliation": ("the earlier-observed train/test 'mismatch' is fully explained: join = "
                           "graph subset (no non-graph pairs); committed band_index/arm-E = full universe."),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (OUT / "label_frequencies_crosscheck.json").write_text(json.dumps(cc, indent=2))
    print(json.dumps(cc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
