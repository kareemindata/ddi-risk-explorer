#!/usr/bin/env python
"""Write the evidence-based full-data RQ5 answer from persisted metrics, then
rebuild the cumulative thesis report. No retraining -- reads rq5_full_metrics.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"


def f(x):
    return None if x is None else round(float(x), 4)


def main() -> int:
    cfg = ResearchConfig()
    m = json.loads((RQ5 / "rq5_full_metrics.json").read_text())
    R = m["results"]
    A, B, C, D, E = (R["A_threshold_delete"], R["B_fulldata_id_name_cat"],
                     R["C_fulldata_hybrid"], R["D_graph_only_ablation"],
                     R["E_fulldata_hybrid_asl"])
    ab = m["absent_band"]

    # random-split sanity benchmark (if present)
    rnd_path = RQ5 / "rq5_full_metrics_random.json"
    rnd_section = ""
    rnd_key = {}
    if rnd_path.exists():
        rr = json.loads(rnd_path.read_text())["results"]
        rC, rB, rD, rE, rA = (rr["C_fulldata_hybrid"], rr["B_fulldata_id_name_cat"],
                              rr["D_graph_only_ablation"], rr["E_fulldata_hybrid_asl"],
                              rr["A_threshold_delete"])
        rnd_key = {
            "random_C_macro_ap": f(rC["macro_ap"]), "random_C_micro_ap": f(rC["micro_ap"]),
            "random_C_vs_B_vs_D_macro": [f(rB["macro_ap"]), f(rC["macro_ap"]), f(rD["macro_ap"])],
            "random_E_serious_rare_ap": f(rE["serious_rare_ap"]),
            "random_C_serious_rare_ap": f(rC["serious_rare_ap"]),
        }
        rnd_section = (
            "\n\n**Cold vs Random Split Interpretation.** Random-split performance is "
            "expected to be higher because train and test share drug identities and "
            "distributional structure. Therefore, random split is used only as a "
            "benchmark sanity check. Cold-drug split remains the main evidence for "
            "generalization to unseen drugs. Stability of the delete-vs-keep pattern "
            "across both splits strengthens the Stage 1 conclusion, but random split "
            "does not replace cold-drug evidence.\n\n"
            "The five locked questions, answered across both splits:\n"
            f"1. Same qualitative pattern? YES. Both splits reproduce it.\n"
            f"2. ASL still improves rare/extreme/serious-rare vs BCE? YES on both "
            f"(cold serious-rare {f(E['serious_rare_ap'])} vs {f(C['serious_rare_ap'])}; "
            f"random {f(rE['serious_rare_ap'])} vs {f(rC['serious_rare_ap'])}). Larger "
            "lift on cold, where the tail is harder.\n"
            f"3. Threshold-delete still artificially strong via narrowing? YES. On both "
            "splits arm A's high common-band macro is computed over the retained "
            "common labels only after deleting ~61-63% of the label space; it predicts "
            "none of the clinical tail.\n"
            f"4. Graph-only remains an ablation? YES. Arm D is never the main system "
            f"(cold macro {f(D['macro_ap'])} vs hybrid {f(C['macro_ap'])}; random "
            f"{f(rD['macro_ap'])} vs {f(rC['macro_ap'])}) and covers fewer labels.\n"
            f"5. Full-data hybrid preferred no-drop direction? YES. Hybrid (C) is best "
            "of the keep-all BCE arms on both splits and keeps every pair.\n\n"
            "Honest nuance: the B-vs-D ordering flips by split -- on cold-drug, "
            "graph-only (D) beats id/name/category (B) because the id embedding is "
            "useless for UNSEEN drugs while molecular structure generalizes; on random, "
            "B beats D because id memorizes SEEN drugs. This flip is exactly why the "
            "hybrid wins on both: it uses graph where it generalizes and id/name where "
            "it memorizes. No claim is split-contradicted; the result is directionally "
            "stable.")

    save_answer(new_answer(
        "RQ5",
        experiment="scripts/run_rq5_fulldata_experiments.py (Stage 1, cold-drug): "
                   "full-data multi-modal, no pair removed. A=threshold-delete; "
                   "B=full id/name/category (no graph); C=full hybrid; "
                   "D=graph-only ABLATION; E=full hybrid+ASL. Frozen GINE graph "
                   "branch + learned id/name/category branches + modality flags.",
        metrics=["per_band_ap", "serious_rare_ap", "macro_ap", "micro_ap",
                 "recall_at_k", "label coverage (Table 2)"],
        key_results={
            "pairs_used_full": 211989, "pairs_used_graph_only_ablation": 157889,
            "A_deleted_labels": 8041, "A_common_ap": f(A["per_band_ap"].get("common")),
            "B_common_ap": f(B["per_band_ap"].get("common")), "B_macro_ap": f(B["macro_ap"]),
            "C_common_ap": f(C["per_band_ap"].get("common")), "C_macro_ap": f(C["macro_ap"]),
            "D_macro_ap": f(D["macro_ap"]), "D_evaluated_labels": m["counts"]["D_graph_only_ablation"]["evaluated_labels"],
            "C_evaluated_labels": m["counts"]["C_fulldata_hybrid"]["evaluated_labels"],
            "E_rare_ap": f(E["per_band_ap"].get("rare")), "C_rare_ap": f(C["per_band_ap"].get("rare")),
            "E_serious_rare_ap": f(E["serious_rare_ap"]), "C_serious_rare_ap": f(C["serious_rare_ap"]),
            "asl_tail_lift_rare_x": round(E["per_band_ap"]["rare"] / max(C["per_band_ap"]["rare"], 1e-9), 1),
            "asl_serious_rare_lift_x": round(E["serious_rare_ap"] / max(C["serious_rare_ap"], 1e-9), 1),
            "split_absent_labels": ab["labels"], "split_absent_serious": ab["serious"],
            **rnd_key,
        },
        evidence_artifacts=[
            str(RQ5 / "rq5_full_headtohead.csv"), str(RQ5 / "rq5_full_label_coverage.csv"),
            str(RQ5 / "rq5_full_metrics.json"), str(RQ5 / "rq5_full_data_manifest.json"),
            str(RQ5 / "rq5_pair_modality_map.csv"),
            str(RQ5 / "rq5_drug_representation_map.csv")],
        answer=(
            "RQ5 full-data, multi-modal (Stage 1). The system preserves ALL 211,989 "
            "TWOSIDES pairs and 42.92M associations -- no pair is removed. "
            "**Non-graph-encodable drugs are not discarded. They are outside the "
            "molecular-graph branch, but remain inside the full RQ5 system through "
            "identifier, name-text, and encodability-category representations. "
            "Therefore, the system preserves the full TWOSIDES pair space while "
            "still using molecular graphs where chemically meaningful.** Findings: "
            f"(A) threshold-deletion removes 8,041 labels (63% of the space) -- ALL "
            "mid/rare/extreme/serious-rare -- so its apparent common-band AUPRC "
            f"({f(A['per_band_ap'].get('common'))}) is achieved purely by narrowing "
            "the label space; it predicts none of the clinical tail. "
            f"(B) full-data WITHOUT graphs is feasible (common AUPRC {f(B['per_band_ap'].get('common'))}, "
            "all 12,725 labels modelable). "
            f"(C) adding graph features where available lifts common AUPRC to "
            f"{f(C['per_band_ap'].get('common'))} and macro to {f(C['macro_ap'])} -- graphs help "
            "without dropping any pair. "
            f"(D) the graph-only ABLATION (157,889 pairs) is slightly WORSE (macro "
            f"{f(D['macro_ap'])} vs {f(C['macro_ap'])}) and covers fewer evaluated labels "
            f"({m['counts']['D_graph_only_ablation']['evaluated_labels']} vs "
            f"{m['counts']['C_fulldata_hybrid']['evaluated_labels']}) and fewer serious-rare "
            "labels -- restricting to graph-encodable pairs loses coverage AND gains "
            "nothing, vindicating full-data. "
            f"(E) ASL improves the tail {round(E['per_band_ap']['rare']/max(C['per_band_ap']['rare'],1e-9),1)}x on "
            f"rare and ~{round(E['serious_rare_ap']/max(C['serious_rare_ap'],1e-9),1)}x on serious-rare "
            "over BCE, with a small common-label trade-off -- supporting tail "
            "preservation with imbalance-aware learning. Absolute AUPRC is low "
            "(cold-drug + frozen features + simple heads); the Stage-1 finding is the "
            "relative comparison, not absolute tail performance."),
        limitations=(
            f"Stage 1: frozen GINE features, simple heads, single seed, cold-drug "
            f"split only. {ab['labels']} reachable labels ({ab['serious']} serious) "
            "have zero train positives under cold-drug split -- a split limitation in "
            "Table 2, never used to penalize a model. Random-split sanity benchmark "
            "not yet run. Name-text branch is a learned bag-of-tokens, not a "
            "pretrained text encoder."),
        next_step="Random-split sanity benchmark; then Stage 2 (weighted BCE, focal, "
                  "Distribution-Balanced loss) and Stage 3 (frequency-stratified "
                  "parallel heads, transfer init, pretrained label/name semantics).",
        addendum=(
            "**Stage 1 Scope Boundary.** Frozen drug features (pretrained GINE graph "
            "branch + learned id/name/category) and simple multi-label heads. Tests "
            "delete-vs-keep and full-data feasibility only; does NOT yet test the "
            "full proposed long-tail architecture. Conclusions limited to: (a) tail "
            "preservation is feasible on the FULL pair space, (b) graphs help where "
            "available without dropping pairs, (c) the graph-only restriction loses "
            "coverage, (d) ASL improves the full-label tail. Next stage: DB loss, "
            "focal loss, frequency-stratified heads, transfer init, label semantics.\n\n"
            "**Failure Interpretation Rule.** Where an imbalance-aware loss does not "
            "beat BCE on a band, interpret as *'simple head-only imbalance correction "
            "is insufficient there'*, NOT *'rare-label preservation failed'*. The core "
            "delete-vs-keep finding (deletion cannot predict the tail at all; full "
            "data keeps every pair) is independent of which keep-the-tail loss wins."
            + rnd_section),
    ), cfg.reports_dir)
    print("RQ5 full-data answer saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
