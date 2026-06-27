#!/usr/bin/env python
"""Phase 4A — audit existing metric artifacts against the new schema (flag, never delete)."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "evaluation"
REQUIRED = ["split_id", "evaluated_split", "target_semantics",
            "denominator_label_count", "denominator_pair_count"]

# known metric artifacts + how to classify them (pre-schema -> legacy)
KNOWN = [
    ("artifacts/metrics/results_warm.json", "warm_transductive", "warm_seen_drugs", "Layer-1/2 warm metrics (published GNN paper)"),
    ("artifacts/metrics/results_cold.json", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "Layer-1/2 cold = SEMI-cold (>=1 unseen); NOT strict"),
    ("artifacts/metrics/results_ms_cold_42.json", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "multiseed semi-cold"),
    ("artifacts/research/rq5/rq5_full_metrics.json", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "RQ5 arms A-H, semi-cold; serious-rare 771 (semi-cold bands)"),
    ("artifacts/research/rq5/rq5_multiseed_summary.csv", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "multiseed 3B vs ASL; semi-cold"),
    ("artifacts/research/rq5/rq5_stage3b_metrics.json", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "stage 3 stratified; semi-cold"),
    ("artifacts/research/reports/benchmark_protocol_result.json", "frequent_balanced_benchmark", "benchmark_frequent_balanced", "Decagon-matched 964 / freq>=500; warm balanced"),
    ("artifacts/research/rq5/rq5_full_metrics_random.json", "warm_transductive", "warm_seen_drugs", "random-split sanity"),
    ("artifacts/metrics/calibration_cold.json", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "ECE/Brier semi-cold"),
    ("artifacts/research/product_eval/", "semi_cold_at_least_one_unseen_pair_disjoint", "semi_cold_at_least_one_unseen", "phase4 calibration/triage; semi-cold"),
]


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path, inferred_split, inferred_cold, note in KNOWN:
        p = ROOT / path
        exists = p.exists()
        has_fields = False
        if exists and p.suffix == ".json":
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                has_fields = all(f in txt for f in REQUIRED)
            except Exception:
                has_fields = False
        rows.append({
            "artifact": path, "exists": exists,
            "schema_conformant": has_fields,
            "status": "schema_v1" if has_fields else "legacy_pre_schema",
            "inferred_evaluated_split": inferred_split,
            "inferred_cold_status": inferred_cold,
            "calls_itself_strict_cold": False,
            "relabel_instruction": ("OK" if has_fields else
                                    f"FLAG legacy; on cite, attach evaluated_split={inferred_split}; "
                                    "never relabel as strict_drug_disjoint_cold"),
            "note": note,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metric_artifact_audit.csv", index=False)
    summary = {"_provenance": {"date": "2026-06-26", "commit": commit(), "script": "scripts/phase4_metric_audit.py"},
               "n_artifacts_audited": len(df), "n_legacy": int((df.status == "legacy_pre_schema").sum()),
               "n_schema_v1": int((df.status == "schema_v1").sum()),
               "rule": "legacy metrics are FLAGGED, never deleted; old semi-cold metrics MUST NOT be relabeled strict cold"}
    (OUT / "_metric_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(df[["artifact", "status", "inferred_evaluated_split"]].to_string(index=False))
    print("\n", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
