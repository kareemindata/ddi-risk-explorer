#!/usr/bin/env python
"""Phase 3 / Squad 6 — feature leakage audit + split-artifact lineage.

Classifies every model feature and split-related artifact by data lineage so no
outcome-derived / test-derived quantity can enter a training-time decision.
Registry compiled from code reads (multimodal.py, run_layered_experiment.py,
losses.py). No training.

Out -> artifacts/research/splits/{feature_leakage_audit.csv, split_artifact_lineage.json}
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "splits"


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


# feature, source(code ref), lineage, used_as, allowed_as_model_input, note
FEATURES = [
    ("graph_emb (frozen GINE 128)", "multimodal.py:65,96-104", "public_pre_prediction",
     "model_input", "yes", "pretrained on DrugBank; structure-only; target-independent; frozen"),
    ("has_graph modality flag", "multimodal.py:65-66", "public_pre_prediction",
     "model_input", "yes", "representation-quality flag; absence-as-information"),
    ("rxnorm_id embedding", "multimodal.py:43,68; load_everything:53-54", "train_derived_identity",
     "model_input", "conditional", "vocab = ALL 1,916 drugs; held-out (292) rows random+untrained in "
     "cold (never in train pairs); transductive in warm. OOV/no-ID ablation REQUIRED before any "
     "cold-drug generalization claim (semi-cold optimism via seen partner)."),
    ("name-token EmbeddingBag", "multimodal.py:45,70", "public_pre_prediction",
     "model_input", "yes", "drug name tokens; public; target-independent"),
    ("category embedding", "multimodal.py:47,72", "public_pre_prediction",
     "model_input", "yes", "product-type; public; target-independent"),
    ("pair features [r1,r2,|r1-r2|,r1*r2]", "multimodal.py:forward", "derived_from_drug_reps",
     "model_input", "yes", "symmetric pair construction; no target info"),
    ("train_freq / band", "run_layered_experiment.py:58-62", "train_derived",
     "layer_assignment + loss_weight", "yes", "computed from TRAIN rows only (Y[train].sum(0)); "
     "verified NOT from test/full; drives band + per-layer loss weights"),
    ("severity heuristic", "research/severity.py", "public_pre_prediction",
     "layer_tag + eval", "yes", "label-NAME keyword map; target-independent (Phase-2: 74% default)"),
    ("is_signal (disproportionality)", "build_rq5_dataset.py:69", "full_universe_audit_only",
     "evidence_only", "no", "PRR/ROR/IC computed over ALL pairs incl. test; audit/evidence axis only, "
     "NOT a model input"),
    ("test_freq / n_test_pos", "run_rq5_fulldata_experiments.py:157", "outcome_derived_test",
     "eval_only", "no", "evaluation denominator only; never a training input (verified)"),
    ("valid_freq", "phase2 join", "outcome_derived_valid",
     "eval / early_stopping_set", "no", "valid used only for early stopping; not a feature"),
    ("Y observed matrix (O)", "run_layered_experiment.py:52", "observed_signal",
     "target", "n/a", "binarized observed co-reports; zeros = UNOBSERVED (not negatives)"),
]

ARTIFACTS = {
    "rq5_full_pairs_dataset.csv (split col)": {
        "role": "cold-split assignment (train/valid/test)", "produced_by": "prep_rq5 pipeline",
        "split_type": ">=1-unseen-drug inductive (NOT strictly drug-disjoint)",
        "leakage_class": "pair-disjoint PASS; drug-overlap 1,217 (semi-cold optimism)", "status": "active"},
    "rq5_train_val_test_split.csv": {
        "role": "graph-subset (both-graph, 157,889) split + split_random",
        "produced_by": "prep_rq5 pipeline", "split_type": "graph-only-subset split",
        "leakage_class": "separate universe; used by graph-only ablation", "status": "active-secondary"},
    "rq5_drug_id_vocab.csv": {
        "role": "RxNorm-ID vocabulary (all 1,916 drugs)", "produced_by": "prep_rq5 pipeline",
        "split_type": "n/a", "leakage_class": "includes 292 held-out test drugs; their rows untrained "
        "in cold -> noise not leakage; OOV ablation recommended", "status": "active"},
    "rq5_full_labels.npz (Y)": {
        "role": "observed-positive (O) target matrix 211,989 x 12,725",
        "produced_by": "materialize_rq5", "split_type": "n/a",
        "leakage_class": "98.4% entries UNOBSERVED (treated as zeros by losses); O != Y*", "status": "active"},
    "band_index.train_freq": {
        "role": "per-label train frequency for banding/loss", "produced_by": "load_everything:58-62",
        "split_type": "train-only", "leakage_class": "train-derived; NO test-freq leakage (verified)",
        "status": "active"},
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(FEATURES, columns=["feature", "source_code_ref", "lineage", "used_as",
                                         "allowed_as_model_input", "note"])
    df.to_csv(OUT / "feature_leakage_audit.csv", index=False)
    lineage = {"_provenance": {"date": "2026-06-26", "commit": commit(),
                               "script": "scripts/phase3_feature_lineage.py"},
               "split_artifacts": ARTIFACTS,
               "summary": {
                   "model_inputs_allowed": int((df.allowed_as_model_input == "yes").sum()),
                   "conditional (needs ablation)": int((df.allowed_as_model_input == "conditional").sum()),
                   "forbidden_as_model_input": int((df.allowed_as_model_input == "no").sum()),
                   "outcome_derived_features": int(df.lineage.str.contains("outcome").sum()),
                   "outcome_derived_used_as": "eval_only (none enter training) — verified"}}
    (OUT / "split_artifact_lineage.json").write_text(json.dumps(lineage, indent=2))
    print(df.to_string(index=False))
    print("\nlineage summary:", json.dumps(lineage["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
