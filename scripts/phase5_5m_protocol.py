#!/usr/bin/env python
"""Phase 5.5M-B — dev/final rescue protocol on FRESH strict splits (seeds not in Phase 5).

Predeclared BEFORE any rescue model: 3 development splits (selection) + 3 final-holdout splits
(claim, run once). No architecture/feature/hyperparameter choice may touch the final splits.
Also writes the predeclared molecular claim verdict skeleton.
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_5_build_strict_cold_split as B  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
PU = ROOT / "artifacts" / "research" / "product_universe"
LAY = ROOT / "artifacts" / "research" / "layers"
OUT = ROOT / "artifacts" / "research" / "phase5_5m" / "protocol"
CV = ROOT / "artifacts" / "research" / "phase5_5m" / "claim_verdict"

DEV_SEEDS = [7, 77, 777]            # NOT in Phase-5 {42,123,456}
FINAL_SEEDS = [2024, 4096, 8192]
RATIO, MODE = "A_70_15_15", "label_blind_random"


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True); CV.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str},
                        usecols=["ID1", "ID2"])
    drugs = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])

    def band(tf):
        b = np.full(len(tf), "absent", dtype=object)
        b[tf >= 1] = "extreme"; b[tf >= 10] = "rare"; b[tf >= 50] = "mid"; b[tf >= 200] = "common"
        return b

    rows = []
    for role, seeds in (("dev", DEV_SEEDS), ("final", FINAL_SEEDS)):
        for s in seeds:
            part = B.partition_drugs(drugs, MODE, B.RATIOS[RATIO], s)
            p1 = pairs.ID1.map(part).to_numpy(); p2 = pairs.ID2.map(part).to_numpy()
            ps = np.where(p1 == p2, p1, "x")
            tr = np.where(ps == "train")[0]; te = np.where(ps == "test")[0]
            dtr = set(pairs.ID1.values[tr]) | set(pairs.ID2.values[tr])
            dte = set(pairs.ID1.values[te]) | set(pairs.ID2.values[te])
            tf = np.asarray(Y[tr].sum(0)).ravel().astype(int)
            ef = np.asarray(Y[te].sum(0)).ravel().astype(int)
            sr = np.isin(band(tf), ["rare", "extreme"]) & sev
            rows.append({"split_id": f"{RATIO}|{MODE}|s{s}", "role": role, "seed": s,
                         "train_pairs": len(tr), "test_pairs": len(te),
                         "drug_overlap_train_test": len(dtr & dte),
                         "serious_rare_test_evaluable": int((sr & (ef > 0)).sum()),
                         "gate_pass": bool(len(dtr & dte) == 0 and len(te) >= 3000)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dev_final_split_assignment.csv", index=False)

    verdict = pd.DataFrame([
        {"verdict_option": "A_supported", "predeclared_condition":
         "rescue model (MB1/MB2/...) beats ASL(M3) serious-rare on FINAL holdout, paired CI excludes 0, "
         "AND beats M9, AND improvement NOT concentrated in 1-2 labels (helped/hurt), AND explainable "
         "via molecular anchors/label-group transfer, AND does not destroy common", "status": "PENDING"},
        {"verdict_option": "B_partially_supported", "predeclared_condition":
         "above holds only on small-molecule subset OR a specific medical label group", "status": "PENDING"},
        {"verdict_option": "C_unsupported_current_impl", "predeclared_condition":
         "MB1 and MB2 attempted but neither beats ASL serious-rare on dev/final (CI includes 0)", "status": "PENDING"},
        {"verdict_option": "D_inconclusive", "predeclared_condition":
         "some improvement but CI includes 0 or underpowered", "status": "PENDING"},
        {"verdict_option": "E_not_testable", "predeclared_condition":
         "molecular/mechanism features missing or labels too sparse to estimate", "status": "PENDING"},
    ])
    verdict.to_csv(CV / "molecular_claim_verdict.csv", index=False)

    rep = f"""# Molecular Rescue Protocol (Phase 5.5M-B) — PREDECLARED

> Provenance 2026-06-28 · commit {commit()} · scripts/phase5_5m_protocol.py. Written BEFORE any rescue
> model. **No post-hoc tuning on the Phase-5 12 test splits; no selection on the final holdout.**

## Option B — fresh strict drug-disjoint cold splits (seeds not used in Phase 5)
- **Development (selection):** seeds {DEV_SEEDS} — all architecture/feature/hyperparameter choices here.
- **Final holdout (claim, run ONCE):** seeds {FINAL_SEEDS} — never used for selection.
- Ratio/mode: {RATIO} / {MODE} (random; product-stratified reserved as conservative anchor if needed).

## Paired-comparison rule (carry from Phase 5)
On the FINAL holdout, M3 (ASL) and M9 are **re-run on the same fresh splits** — rescue numbers are
compared to M3/M9 on the SAME split_id (apples-to-apples paired CI), never to Phase-5 split numbers.

## Win condition (predeclared; see molecular_claim_verdict.csv)
A rescue model supports the original claim only if it beats ASL serious-rare on the FINAL holdout with
paired CI excluding 0, beats M9, improves more than 1-2 labels (helped/hurt), is explainable via
molecular anchors, and does not destroy common. **A clean negative after honestly attempting MB1+MB2
is a complete, valid result (verdict C).** No escalation/fishing through MB3-MB6 for a positive.

## Feasibility of the fresh splits
{df.to_string(index=False)}
"""
    (OUT / "molecular_rescue_protocol.md").write_text(rep, encoding="utf-8")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
