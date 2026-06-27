#!/usr/bin/env python
"""Phase 2 — the named denominator table.

Every label/pair/drug count gets a precise NAME, VALUE, MEANING, SOURCE FILE,
COMPUTATION, and EVALUABILITY status — computed from committed data, not paper
text. The report explains WHY 12,725 / 12,503 / 12,268 / 10,773 / 8,041 / 1,195 /
771 / 1,098 differ instead of treating them as interchangeable.

Out (artifacts/research/denominators/):
  denominator_table.csv, denominator_sources.json, denominator_report.md
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
LAY = ROOT / "artifacts" / "research" / "layers"
OUT = ROOT / "artifacts" / "research" / "denominators"


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cov = pd.read_csv(RQ5 / "rq5_full_label_coverage.csv")
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        usecols=["pair_id", "split", "has_graph1", "has_graph2"])
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str})
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    reach = pd.read_csv(RQ5 / "rq5_reachable_labels.csv")
    name_map = json.loads((ROOT / "data" / "twosides_se_name_map.json").read_text())
    old = json.loads((RQ5 / "label_layer_summary.json").read_text())

    bg = (pairs.has_graph1.astype(str).str.lower().isin(["true", "1"]) &
          pairs.has_graph2.astype(str).str.lower().isin(["true", "1"]))
    sp = pairs["split"].value_counts().to_dict()
    cov_by = cov.set_index("Model")

    def covcol(c):
        return {m: int(cov_by.loc[m, c]) for m in cov_by.index}

    R = []  # (key, name, value, meaning, source_file, computation, evaluability)

    def add(k, n, v, mean, src, comp, ev):
        R.append({"key": k, "name": n, "value": v, "meaning": mean,
                  "source_file": src, "computation": comp, "evaluability": ev})

    # ---- labels ----
    add("raw_label_universe", "Raw nameable label universe", len(name_map),
        "all MedDRA terms with a committed name", "data/twosides_se_name_map.json",
        "len(se_name_map) == rows(rq5_label_index)", "n/a (universe)")
    add("reachable_label_universe", "Reachable labels", len(reach),
        "labels with >=1 positive anywhere in the modeled pair set",
        "rq5_reachable_labels.csv", "row count", "reachable")
    add("modeled_label_universe", "Modeled labels (output space)", len(bi),
        "the model's full no-drop output dimension", "rq5_full_label_band_index.csv",
        "row count == raw nameable; INCLUDES 222 unreachable labels", "modeled")
    add("absent_untrainable_label_count", "Absent-from-train labels", int((li.train_freq == 0).sum()),
        "train_freq==0; kept SEPARATE from extreme (222 unreachable + 235 reachable-but-not-in-train)",
        "layers/layer_index.csv", "sum(train_freq==0)", "untrainable")
    add("train_evaluable_label_universe", "Trainable labels", int((li.train_freq > 0).sum()),
        "train_freq>0; == modeled - absent", "layers/layer_index.csv (== coverage Trainable B-H)",
        "sum(train_freq>0) == 12725-457", "trainable")
    add("test_evaluable_label_universe", "Test-evaluable labels (full no-drop)", int((li.test_freq > 0).sum()),
        "labels with >=1 TEST positive (AP defined)", "layers/layer_index.csv (== coverage Evaluated B/C/E/F/G/H)",
        "sum(test_freq>0)", "test-evaluable")
    add("deleted_by_threshold_label_count", "Deleted by >=200 threshold", int((li.train_freq < 200).sum()),
        "labels a >=200 frequency cut removes", "layers/layer_index.csv (== coverage A Deleted-by-Threshold)",
        "sum(train_freq<200) == 12725-4684", "deleted by arm A")
    add("deleted_by_graph_only_label_count", "Trainable labels lost in graph-only ablation",
        int(((li.train_freq > 0) & (li.graph_subset_train_freq.fillna(0) == 0)).sum()),
        "labels with a full train positive but 0 train positives among both-graph pairs",
        "layers/layer_index.csv", "sum(train_freq>0 & graph_subset_train_freq==0)", "ablation-only loss")

    # ---- serious_rare (canonical vs old) ----
    add("serious_rare_total", "serious_rare total (CANONICAL)", int(li.is_serious_rare.sum()),
        "frequency_band in {rare,extreme} AND serious/severe/fatal heuristic (absent EXCLUDED)",
        "layers/layer_index.csv", "sum(is_serious_rare)", "derived view")
    add("serious_rare_total_OLD", "serious_rare total (OLD 4-stratum)", int(old["layers"]["serious_rare"]["n_labels"]),
        "old layer scheme: rare/extreme/ABSENT AND serious (folded absent in)", "rq5/label_layer_summary.json",
        "committed (NOT recomputed)", "legacy")
    add("serious_rare_trainable", "serious_rare trainable (CANONICAL)", int(li.is_serious_rare_trainable.sum()),
        "serious_rare AND train_freq>0 (== total; rare/extreme always >=1)", "layers/layer_index.csv",
        "sum(is_serious_rare_trainable)", "trainable")
    add("serious_rare_test_evaluable", "serious_rare test-evaluable (CANONICAL)",
        int(li.is_serious_rare_test_evaluable.sum()),
        "serious_rare AND test_freq>0", "layers/layer_index.csv", "sum(is_serious_rare_test_evaluable)",
        "test-evaluable")

    # ---- pairs ----
    add("raw_pair_count", "Raw / modeled pairs (no-drop)", len(pairs),
        "all candidate drug pairs among the 1,916 retained products (no-drop keeps non-graph)",
        "rq5_full_pairs_dataset.csv", "row count", "modeled")
    add("modeled_pair_count", "Modeled pairs", len(pairs), "== raw (no-drop)",
        "rq5_full_pairs_dataset.csv", "row count", "modeled")
    add("train_pair_count", "Train pairs", int(sp.get("train", 0)), "cold-split train",
        "rq5_full_pairs_dataset.csv split", "value_counts(split)", "train")
    add("valid_pair_count", "Valid pairs", int(sp.get("valid", 0)), "cold-split valid (early stopping)",
        "rq5_full_pairs_dataset.csv split", "value_counts(split)", "valid")
    add("test_pair_count", "Test pairs", int(sp.get("test", 0)), "cold-split test",
        "rq5_full_pairs_dataset.csv split", "value_counts(split)", "test")
    add("graph_encodable_pair_count", "Graph-encodable pairs (both drugs)", int(bg.sum()),
        "both drugs have a valid molecular graph (== exclusion-ledger 'usable')",
        "rq5_full_pairs_dataset.csv has_graph1&2", "sum(has_graph1 & has_graph2)", "graph-only subset")
    add("non_graph_pair_count", "Non-graph-containing pairs", int((~bg).sum()),
        ">=1 drug lacks a graph; KEPT by no-drop, DELETED by graph-only ablation",
        "rq5_full_pairs_dataset.csv", "sum(not both-graph) == 211989-157889", "kept (no-drop)")

    # per-arm tables
    per_arm_eval = covcol("Evaluated Labels")
    per_arm_sr = covcol("Serious-Rare Evaluated Labels")
    per_arm_pairs = covcol("Pairs Used")

    df = pd.DataFrame(R)
    df.to_csv(OUT / "denominator_table.csv", index=False)

    sources = {"_provenance": {"date": "2026-06-26", "commit": commit(),
                               "script": "scripts/phase2_denominators.py"},
               "denominators": {r["key"]: {"value": r["value"], "source_file": r["source_file"],
                                           "computation": r["computation"]} for r in R},
               "evaluated_label_universe_per_arm": per_arm_eval,
               "serious_rare_evaluated_per_arm": per_arm_sr,
               "pairs_used_per_arm": per_arm_pairs}
    (OUT / "denominator_sources.json").write_text(json.dumps(sources, indent=2))

    # ---------- report ----------
    g = {r["key"]: r["value"] for r in R}
    rows_md = "\n".join(
        f"| `{r['key']}` | {r['value']:,} | {r['meaning']} | `{r['source_file']}` |" for r in R)
    rep = f"""# Denominator Report — Phase 2

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit {commit()}
> · script `scripts/phase2_denominators.py` · every value computed from committed data.

## Named denominator table (centerpiece)

| denominator | value | meaning | source |
|---|---:|---|---|
{rows_md}

### Per-arm (these are NOT interchangeable with the universe counts above)

| arm | evaluated labels | serious-rare evaluated | pairs used |
|---|---:|---:|---:|
""" + "\n".join(f"| {m} | {per_arm_eval[m]:,} | {per_arm_sr[m]:,} | {per_arm_pairs[m]:,} |"
                for m in per_arm_eval) + f"""

## Why the famous numbers differ (the whole point)

- **12,725** `modeled_label_universe` — the model's output space (all nameable MedDRA terms).
- **12,503** `reachable_label_universe` — of those, the ones with >=1 positive anywhere
  ({g['modeled_label_universe']-g['reachable_label_universe']} have zero positives anywhere = unreachable).
- **12,268** `train_evaluable_label_universe` — train_freq>0
  (= 12,725 - **457** absent_untrainable). Note **457 != 222**: 222 are unreachable (0 everywhere),
  the other 235 are reachable in valid/test but absent from TRAIN.
- **10,773** `test_evaluable_label_universe` — labels with a TEST positive, so AP is defined
  (full arms B/C/E/F/G/H). The 1,495 trainable-but-not-test-evaluable labels exist but their cold
  test AP is undefined.
- **8,041** `deleted_by_threshold_label_count` — a >=200 cut removes these (= 12,725 - 4,684 common);
  arm A then reports macro over only 4,684 labels and **0** serious-rare — an easier denominator.
- **1,195 vs 1,098** serious_rare — OLD 4-stratum (rare/extreme/**absent** ∧ serious) vs CANONICAL
  (rare/extreme ∧ serious, absent EXCLUDED). The **{g['serious_rare_total_OLD']-g['serious_rare_total']}**
  difference is exactly the absent-frequency serious labels.
- **771** `serious_rare_test_evaluable` — canonical serious_rare (rare/extreme, hence trainable)
  with a test positive. It matches the full-arm "Serious-Rare Evaluated" because **both are
  restricted to TRAINABLE serious_rare**: the 97 absent-serious labels (verified: **50 of them DO
  have test positives**) are untrainable (train_freq=0) and excluded from evaluation in both schemes
  — NOT because they lack test positives. Arm D (graph-only) drops it to 724; arm A reports **0**.

## Provenance reconciliations (previously-flagged 'mysteries', now resolved)

- **"Pairs Used 173,850"** = `train_pair_count` + `test_pair_count` = {g['train_pair_count']:,} +
  {g['test_pair_count']:,} (valid held out for early stopping). Arm D's 129,174 = train+test on the
  157,889 both-graph subset.
- **graph-only deletes {g['non_graph_pair_count']:,} pairs** (== exclusion-ledger
  'excluded >=1 drug unresolved'); the no-drop universe re-includes them. {g['deleted_by_graph_only_label_count']}
  trainable labels become unlearnable in that ablation (occur only in non-graph pairs).
- **`rq5_associations.csv` is the both-graph ledger** (157,889 pairs / 34.66 M positives), NOT the
  full universe — see `layers/label_frequencies_crosscheck.json`. Full-universe `valid_freq` per
  label is therefore **not reproducible from committed artifacts** (OPEN ITEM for the Data squad).

## Acceptance criteria
- [x] every count has name + value + source + computation + evaluability
- [x] no "all labels" without defining raw / modeled / evaluated
- [x] differing denominators explained, not forced to match
- [ ] **OPEN**: full-universe per-label valid_freq not reproducible (no full ledger committed)
"""
    (OUT / "denominator_report.md").write_text(rep, encoding="utf-8")
    print(df.to_string(index=False))
    print("\nper-arm evaluated:", per_arm_eval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
