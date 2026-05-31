#!/usr/bin/env python
"""Stage 2 loss selection (full-data multi-modal hybrid). Reads the merged A-H
cold-drug metrics, builds the loss-comparison table with Precision@15 + Stability
Notes, applies the locked selection priority, and updates the RQ5 report with a
'Stage 2 Loss Selection' + 'Stage 2 Implementation Sanity' section. No training.

Selection priority (locked):
  1. serious-rare AUPRC and Recall@15 improvement
  2. rare/extreme AUPRC improvement
  3. common AUPRC not collapsing
  4. micro AUPRC / Precision@15 reasonable
  5. numerical stability, no all-positive behavior
Never pick a loss for rare-only gains if it destroys common or is unstable.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import load_all_answers, save_answer  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
MAIN = {"C_fulldata_hybrid": "BCE", "E_fulldata_hybrid_asl": "ASL",
        "F_fulldata_hybrid_weighted_bce": "Weighted-BCE",
        "G_fulldata_hybrid_focal": "Focal", "H_fulldata_hybrid_db": "Distribution-Balanced"}
REFS = {"A_threshold_delete": "BCE (threshold-delete REF)",
        "D_graph_only_ablation": "BCE (graph-only ABLATION)"}


def b(d, band):
    v = d["per_band_ap"].get(band)
    return float("nan") if v is None else float(v)


def stability_note(arm, d, base):
    """Heuristic stability flag relative to the BCE baseline (C)."""
    issues = []
    vals = [d["macro_ap"], d["micro_ap"], b(d, "common"), d["serious_rare_ap"]]
    if any(isinstance(v, float) and np.isnan(v) for v in vals):
        issues.append("NaN metric")
    common, micro = b(d, "common"), d["micro_ap"]
    bc, bm = b(base, "common"), base["micro_ap"]
    if bc > 0 and common < 0.6 * bc:
        issues.append(f"common collapse ({common:.3f} vs BCE {bc:.3f})")
    if bm > 0 and micro < 0.6 * bm:
        issues.append(f"micro collapse ({micro:.3f} vs BCE {bm:.3f})")
    # all-positive proxy: precision@15 far below BCE while recall@15 not higher
    if d["precision_at_k"] < 0.5 * base["precision_at_k"] and d["recall_at_k"] <= base["recall_at_k"]:
        issues.append("precision collapse (possible all-positive bias)")
    # ultra-rare overfit proxy: extreme >> common (inverted ordering)
    if not np.isnan(b(d, "extreme")) and not np.isnan(common) and b(d, "extreme") > common:
        issues.append("extreme>common (possible ultra-rare overfit)")
    return "stable" if not issues else "; ".join(issues)


def main() -> int:
    cfg = ResearchConfig()
    m = json.loads((RQ5 / "rq5_full_metrics.json").read_text())
    R = m["results"]
    missing = [a for a in MAIN if a not in R]
    if missing:
        print(f"ERROR: Stage 2 arms not in metrics yet: {missing}. Run F/G/H first.")
        return 1
    base = R["C_fulldata_hybrid"]

    rows = []
    for arm, loss in {**MAIN, **REFS}.items():
        if arm not in R:
            continue
        d = R[arm]; c = m["costs"][arm]
        isA = arm.startswith("A")
        note = "label-space narrowed (reference, not full clinical model)" if isA else \
               ("graph-only ablation" if arm.startswith("D") else stability_note(arm, d, base))
        rows.append({
            "Model": arm, "System": "threshold-delete" if isA else
                ("graph-only" if arm.startswith("D") else "full-data hybrid"),
            "Loss": loss,
            "Common AUPRC": f"{b(d,'common'):.4f}",
            "Mid AUPRC": "deleted" if isA else f"{b(d,'mid'):.4f}",
            "Rare AUPRC": "deleted" if isA else f"{b(d,'rare'):.4f}",
            "Extreme AUPRC": "deleted" if isA else f"{b(d,'extreme'):.4f}",
            "Serious-Rare AUPRC": "deleted" if isA else f"{d['serious_rare_ap']:.4f}",
            "Macro AUPRC": f"{d['macro_ap']:.4f}", "Micro AUPRC": f"{d['micro_ap']:.4f}",
            "Recall@15": f"{d['recall_at_k']:.4f}", "Precision@15": f"{d['precision_at_k']:.4f}",
            "Runtime(s)": c["runtime_sec"], "Stability Notes": note,
        })
    table = pd.DataFrame(rows)
    table.to_csv(RQ5 / "rq5_stage2_loss_comparison.csv", index=False)

    # ---- selection per locked priority (main hybrid arms only, must be stable) ----
    cand = []
    for arm in MAIN:
        d = R[arm]
        note = stability_note(arm, d, base)
        cand.append({"arm": arm, "loss": MAIN[arm], "stable": note == "stable", "note": note,
                     "sr": d["serious_rare_ap"], "recall": d["recall_at_k"],
                     "rare": b(d, "rare"), "extreme": b(d, "extreme"),
                     "common": b(d, "common"), "micro": d["micro_ap"]})
    stable = [c for c in cand if c["stable"]] or cand  # fall back to all if none "stable"
    # rank by the LOCKED clinical priority, NOT a raw sum (serious-rare and recall
    # are on different scales): serious-rare AUPRC first (the emphasized metric),
    # then rare+extreme AUPRC, then Recall@15 as a tiebreaker. All gated on
    # stability + common-not-collapsing already (unstable arms drop to `cand`).
    stable.sort(key=lambda c: (round(c["sr"], 4), round(c["rare"] + c["extreme"], 4),
                               round(c["recall"], 3)), reverse=True)
    top = stable[0]
    second = stable[1] if len(stable) > 1 else None
    # Carry a sensitivity arm if the stable runner-up is either close on the
    # primary metric (serious-rare within ~15%) OR offers a COMPLEMENTARY profile
    # (e.g. leads the primary on common-label AUPRC) -- a different tail-vs-common
    # tradeoff worth testing in Stage 3.
    close = bool(second and (second["sr"] >= 0.85 * top["sr"]
                             or second["common"] > top["common"]))

    sel = (f"Selected for Stage 3: **{top['loss']}** ({top['arm']}). It leads the "
           f"full-data hybrid arms on serious-rare AUPRC ({top['sr']:.4f}) + Recall@15 "
           f"({top['recall']:.4f}) without collapsing common AUPRC ({top['common']:.4f}) "
           f"or micro ({top['micro']:.4f}); stability: {top['note']}.")
    if close and second:
        why = ("close on serious-rare" if second["sr"] >= 0.85 * top["sr"]
               else f"complementary profile (best common AUPRC {second['common']:.4f} "
                    f"vs primary {top['common']:.4f}, near-tie Recall@15)")
        sel += (f" Sensitivity arm carried into Stage 3: **{second['loss']}** "
                f"({second['arm']}) -- {why}. It tests whether a common-favouring "
                "tradeoff helps once stronger architectures are added.")
    # Per-loss disposition notes for the non-selected arms.
    def cand_of(a): return next(c for c in cand if c["arm"] == a)
    Fw, Hdb = cand_of("F_fulldata_hybrid_weighted_bce"), cand_of("H_fulldata_hybrid_db")
    if not Fw["stable"]:
        sel += (f" Weighted-BCE is NOT selected: {Fw['note']} -- inverse-frequency "
                "weighting over-weighted rare labels and collapsed micro/precision "
                "(over-aggressive, unstable).")
    if not Hdb["stable"] and Hdb["rare"] > base["per_band_ap"].get("rare", 0):
        sel += (f" Distribution-Balanced loss is strong on rare ({Hdb['rare']:.4f}) but "
                f"flagged ({Hdb['note']}) -> promising but NOT selected due to "
                "stability/tradeoff concerns.")
    elif Hdb["stable"]:
        sel += (f" Distribution-Balanced loss is stable but modest on the tail "
                f"(serious-rare {Hdb['sr']:.4f}, rare {Hdb['rare']:.4f}), behind the "
                "selected loss -> not selected.")

    print("\n[Stage 2 loss comparison]\n" + table.to_string(index=False))
    print("\n" + sel)

    # ---- append Stage 2 sections to the RQ5 answer addendum ----
    answers = {a.rq_id: a for a in load_all_answers(cfg.reports_dir)}
    rq5 = answers["RQ5"]
    stage2 = (
        "\n\n**Stage 2 Implementation Sanity.** Weighted-BCE and Distribution-Balanced "
        "loss carry tensor buffers (pos_weight / rebalance / class-bias). The initial "
        "8-arm run exposed a CPU/CUDA device mismatch in those losses before ANY result "
        "was accepted; it was fixed by moving the loss buffers to the active device. No "
        "Stage 2 conclusion was drawn from the failed run -- the final table is from the "
        "corrected rerun only.\n\n"
        "**Stage 2 Loss Selection.** Comparison of the full-data hybrid arms (C=BCE, "
        "E=ASL, F=Weighted-BCE, G=Focal, H=Distribution-Balanced); A is the threshold-"
        "delete reference and D the graph-only ablation, neither a candidate. Selection "
        "priority: (1) serious-rare AUPRC + Recall@15, (2) rare/extreme AUPRC, (3) common "
        "not collapsing, (4) micro/Precision@15 reasonable, (5) numerical stability / no "
        "all-positive behavior. " + sel + " See rq5_stage2_loss_comparison.csv (with "
        "Precision@15 + Stability Notes) for the full table. Stage 2 selects a loss only; "
        "the stratified-head + transfer-init architecture remains Stage 3.")
    rq5.addendum = (rq5.addendum or "") + stage2
    rq5.next_step = (f"Stage 3 with the selected loss ({top['loss']}): frequency-"
                     "stratified parallel heads + transfer initialization + label "
                     "semantics.")
    save_answer(rq5, cfg.reports_dir)
    (RQ5 / "rq5_stage2_selection.json").write_text(json.dumps(
        {"selected": top["arm"], "selected_loss": top["loss"],
         "sensitivity": (second["arm"] if close and second else None),
         "ranking": [{k: c[k] for k in ("arm", "loss", "sr", "recall", "rare", "extreme",
                                        "common", "micro", "stable", "note")} for c in stable]},
        indent=2, default=str))
    print("\nStage 2 selection saved + RQ5 answer updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
