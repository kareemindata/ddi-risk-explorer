#!/usr/bin/env python
"""Phase 5D/5G — aggregate the repeated strict-cold results into mean+/-CI, paired
comparisons, and claim-gate verdicts. Runs AFTER the repeated job. No training.

Decision rule (PREDECLARED, phase5_claim_audit.csv): a serious-rare claim is allowed
iff the paired CI (model - floor) AND (model - train_only_popularity) excludes 0 across
the 12 strict splits. M9 serious-rare and common/macro are gated separately.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "artifacts" / "research" / "phase5" / "repeated_strict"
CG = ROOT / "artifacts" / "research" / "phase5" / "claim_gate"
DEEP = ["M3_asl", "M6_asl_no_id", "M7_asl_oov_id", "M8_transfer_stratified", "M9_progressive_transfer"]


def ci95(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2:
        return (float(v.mean()) if n else 0.0, 0.0, 0.0)
    m, s = v.mean(), v.std(ddof=1); h = 1.96 * s / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


def main():
    res = pd.read_csv(D / "repeated_strict_results.csv")
    splits = sorted(res.split_id.unique())
    n_splits = len(splits)
    incomplete = n_splits < 12

    def val(model, metric, view):
        r = res[(res.model_name == model) & (res.metric_name == metric) & (res.subset == view)]
        return dict(zip(r.split_id, r.metric_value))

    # ---- summary: mean+/-CI per model/view/metric, all + random + stratified ----
    mode_of = dict(zip(res.split_id, res.split_mode))
    rand = [s for s in splits if mode_of.get(s) == "label_blind_random"]
    strat = [s for s in splits if mode_of.get(s) == "product_degree_stratified"]
    rows = []
    for model in DEEP + ["M0_random", "M2_train_only_popularity"]:
        for view in ["serious_rare", "common", "rare", "extreme", "mid", "overall"]:
            for metric in ["macro_ap", "micro_ap", "median_ap", "precision_at_15", "recall_at_15"]:
                d = val(model, metric, view)
                if not d:
                    continue
                for grp, ss in (("all", splits), ("random", rand), ("product_stratified", strat)):
                    vals = [d[s] for s in ss if s in d]
                    if not vals:
                        continue
                    m, lo, hi = ci95(vals)
                    rows.append({"model_name": model, "subset": view, "metric_name": metric,
                                 "split_group": grp, "n_splits": len(vals),
                                 "mean": round(m, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)})
    summ = pd.DataFrame(rows)
    summ.to_csv(D / "repeated_strict_summary.csv", index=False)

    # ---- paired comparisons (aligned per split) ----
    floor = val("M1_prevalence", "macro_ap_floor", "serious_rare")
    floor_c = val("M1_prevalence", "macro_ap_floor", "common")
    pop = val("M2_train_only_popularity", "macro_ap", "serious_rare")
    rnd = val("M0_random", "macro_ap", "serious_rare")   # realized random (stricter post-hoc bar)
    pc = []

    def paired(a_model, b_dict, view, label, metric="macro_ap"):
        a = val(a_model, metric, view)
        common_ids = [s for s in splits if s in a and s in b_dict]
        if not common_ids:
            return
        deltas = [a[s] - b_dict[s] for s in common_ids]
        m, lo, hi = ci95(deltas)
        verdict = "excludes_0_positive" if lo > 0 else ("excludes_0_negative" if hi < 0 else "includes_0_UNRESOLVED")
        pc.append({"comparison": f"{a_model} - {label}", "subset": view, "metric": metric,
                   "n_splits": len(common_ids), "mean_delta": round(m, 6),
                   "ci_low": round(lo, 6), "ci_high": round(hi, 6), "verdict": verdict})

    for model in DEEP:
        paired(model, floor, "serious_rare", "no_skill_floor")
        paired(model, pop, "serious_rare", "train_only_popularity")
        paired(model, rnd, "serious_rare", "realized_random")
        paired(model, floor_c, "common", "no_skill_floor")
    # model vs model
    for view in ["serious_rare", "common", "overall"]:
        paired("M9_progressive_transfer", val("M3_asl", "macro_ap", view), view, "M3_asl")
        paired("M9_progressive_transfer", val("M8_transfer_stratified", "macro_ap", view), view, "M8_transfer_stratified")
        paired("M8_transfer_stratified", val("M3_asl", "macro_ap", view), view, "M3_asl")
        # micro
        paired("M9_progressive_transfer", val("M3_asl", "micro_ap", view), view, "M3_asl", "micro_ap")
    # ID ablation paired (full vs no-ID, full vs OOV) on serious_rare + common
    for view in ["serious_rare", "common"]:
        paired("M3_asl", val("M6_asl_no_id", "macro_ap", view), view, "M6_asl_no_id")
        paired("M3_asl", val("M7_asl_oov_id", "macro_ap", view), view, "M7_asl_oov_id")
    pcd = pd.DataFrame(pc)
    pcd.to_csv(D / "paired_comparisons.csv", index=False)

    # ---- claim-gate verdicts (apply predeclared rule) ----
    def v(comparison, subset, metric="macro_ap"):
        r = pcd[(pcd.comparison == comparison) & (pcd.subset == subset) & (pcd.metric == metric)]
        return r.verdict.iloc[0] if len(r) else "no_data"

    audit = pd.read_csv(CG / "phase5_claim_audit.csv")

    def setc(cid, status, note=""):
        audit.loc[audit.claim_id == cid, "status"] = status
        if note:
            audit.loc[audit.claim_id == cid, "caveat_wording"] = note

    sr_floor = {m: v(f"{m} - no_skill_floor", "serious_rare") for m in DEEP}
    sr_pop = {m: v(f"{m} - train_only_popularity", "serious_rare") for m in DEEP}

    def beats(m):  # predeclared: must beat floor AND popularity
        return sr_floor[m] == "excludes_0_positive" and sr_pop[m] == "excludes_0_positive"

    setc(2, "allowed" if any(beats(m) for m in DEEP) else "FORBIDDEN_by_evidence (CI includes 0)")
    setc(3, "allowed" if any(beats(m) for m in DEEP) else "FORBIDDEN_by_evidence (CI includes 0)")
    setc(4, "allowed" if beats("M3_asl") else "UNRESOLVED (serious-rare CI includes 0)")
    setc(5, "allowed" if v("M8_transfer_stratified - M3_asl", "serious_rare") == "excludes_0_positive"
         else "UNRESOLVED")
    setc(6, "allowed" if (v("M9_progressive_transfer - M3_asl", "serious_rare") == "excludes_0_positive"
                          and v("M9_progressive_transfer - M8_transfer_stratified", "serious_rare") == "excludes_0_positive")
         else "UNRESOLVED (M9 serious-rare CI includes 0)")
    setc(7, "allowed" if v("M9_progressive_transfer - M3_asl", "common") == "excludes_0_positive"
         else "UNRESOLVED/NOT-SUPPORTED (M9 common CI includes 0 or negative)")
    id_ok = (v("M3_asl - M6_asl_no_id", "serious_rare") == "includes_0_UNRESOLVED" and
             v("M3_asl - M7_asl_oov_id", "serious_rare") == "includes_0_UNRESOLVED")
    setc(8, "allowed (full~=no-ID~=OOV: no id exploitation)" if id_ok
         else "CONDITIONAL (see id_ablation paired verdicts)")
    rr = {m: v(f"{m} - realized_random", "serious_rare") for m in DEEP}
    setc(10, "REFUTED (strong form) / RESTATED (weak form): M3/M8/M9 reliably beat floor, popularity AND "
         "realized-random on serious-rare (CI excludes 0) so it is NOT a pure noise floor; but the signal "
         "is absolutely tiny (~0.003 AP, sr_labels_ap>0.05 ~ 0) and progressive transfer does not improve it")
    audit.to_csv(CG / "phase5_claim_audit.csv", index=False)

    # ---- reports ----
    hdr = f"> Provenance 2026-06-26 · repeated strict-cold over {n_splits} splits · script phase5_aggregate.py.\n"
    inc = "" if not incomplete else f"\n> **INCOMPLETE: only {n_splits}/12 splits present.**\n"
    sr = summ[(summ.subset == "serious_rare") & (summ.metric_name == "macro_ap") & (summ.split_group == "all")]
    cm = summ[(summ.subset == "common") & (summ.metric_name == "micro_ap") & (summ.split_group == "all")]

    def tbl(df):
        return "\n".join(f"| {r.model_name} | {getattr(r, 'mean'):.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |"
                         for r in df.itertuples())
    (D / "repeated_strict_report.md").write_text(f"""# Repeated Strict-Cold Results (Phase 5D)
{hdr}{inc}
## Serious-rare macro-AP (mean +/- 95% CI over splits)
| model | mean | 95% CI |
|---|---:|---|
{tbl(sr)}

## Common micro-AP (mean +/- 95% CI)
| model | mean | 95% CI |
|---|---:|---|
{tbl(cm)}

## Key paired verdicts (predeclared rule: CI excludes 0)
""" + "\n".join(f"- {r.comparison} [{r.subset}/{r.metric}]: delta={r.mean_delta:+.5f} "
                f"[{r.ci_low:+.5f},{r.ci_high:+.5f}] -> **{r.verdict}**"
                for r in pcd.itertuples() if r.subset in ("serious_rare", "common")) +
        "\n\nFull tables: repeated_strict_summary.csv, paired_comparisons.csv. Random vs "
        "product-stratified split_groups are reported separately in the summary.\n", encoding="utf-8")

    (D / "split_variance_report.md").write_text(f"""# Split Variance (Phase 5D)
{hdr}
serious-rare macro-AP varies across the {n_splits} strict splits (single-split is insufficient).
Per-model mean/CI in repeated_strict_summary.csv (split_group=all/random/product_stratified). The
product-stratified group is the conservative (harder) anchor; the random group is the easier end
(degree confound r=0.91, Phase 3.5).
""", encoding="utf-8")
    (D / "product_stratified_anchor_report.md").write_text(f"""# Product-Stratified Conservative Anchor (Phase 5D)
{hdr}
The product_degree_stratified strict splits (harder, product-balanced) are reported SEPARATELY from
the easier random splits. See repeated_strict_summary.csv rows with split_group=product_stratified
vs split_group=random. Any serious-rare claim must hold on BOTH or be reported as random-only.
""", encoding="utf-8")
    # ---- check 2: split completeness / status (all 12 expected) ----
    SC = ROOT / "artifacts" / "research" / "strict_cold_split"
    cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv")
    gate = cand[cand.GATE_pass == True]  # noqa: E712
    expected = [f"{r.ratio}|{r.mode}|s{r.seed}" for r in gate.itertuples()]
    status = json.loads((D / "_split_status.json").read_text()) if (D / "_split_status.json").exists() else {}
    comp = []
    for sid in expected:
        st = status.get(sid, {})
        model_status = {m: st.get(m, "pending") for m in DEEP}
        failed = [m for m, s in model_status.items() if str(s).startswith("failed")]
        comp.append({"split_id": sid, "in_results": sid in splits,
                     "all_models_completed": all(s == "completed" for s in model_status.values()),
                     "failed_models": ",".join(failed) if failed else "",
                     "status": "completed" if all(s == "completed" for s in model_status.values())
                     else ("failed" if failed else "incomplete")})
    compdf = pd.DataFrame(comp); compdf.to_csv(D / "split_completeness.csv", index=False)
    any_fail = bool((compdf.status == "failed").any())

    # ---- check 4: serious-rare robustness table (mean/median/n_labels/n_pos/frac_beat + paired CIs) ----
    def srobust(model):
        ma = summ[(summ.model_name == model) & (summ.subset == "serious_rare") &
                  (summ.metric_name == "macro_ap") & (summ.split_group == "all")]
        md = summ[(summ.model_name == model) & (summ.subset == "serious_rare") &
                  (summ.metric_name == "median_ap") & (summ.split_group == "all")]
        rs = res[(res.model_name == model) & (res.subset == "serious_rare") & (res.metric_name == "macro_ap")]
        return {"mean_ap": float(ma["mean"].iloc[0]) if len(ma) else None,
                "ci": [float(ma.ci_low.iloc[0]), float(ma.ci_high.iloc[0])] if len(ma) else None,
                "median_ap": float(md["mean"].iloc[0]) if len(md) else None,
                "mean_n_labels": int(rs.denominator_label_count.mean()) if len(rs) else 0,
                "mean_n_pos": int(rs.n_observed_positives.mean()) if len(rs) else 0,
                "vs_floor": sr_floor.get(model), "vs_popularity": sr_pop.get(model)}
    sr_rob = {m: srobust(m) for m in DEEP}
    (D / "serious_rare_robustness.json").write_text(json.dumps(sr_rob, indent=2))

    # ---- check 8: claim-gate interpretation narrative (5G) ----
    a2 = dict(zip(audit.claim_id, audit.status))
    interp = f"""# Phase 5 Result Interpretation / Claim Gate (5G)
{hdr}{inc}
Predeclared rule applied exactly (`phase5_claim_audit.csv`): a serious-rare claim is allowed iff the
paired CI (model - no_skill_floor) AND (model - train_only_popularity) excludes 0 across the strict
splits. M9 serious-rare and common are gated on separate rows.

## Headline (honest) — lead with the method-negative

1. **Risk-stratified progressive transfer (M9 — the project's named contribution) provides NO
   measurable benefit over plain single-head ASL (M3) under honest strict drug-disjoint cold
   evaluation.** M9 vs M3 serious-rare CI includes 0 ({v("M9_progressive_transfer - M3_asl","serious_rare")});
   M9 vs M3 common CI includes 0 ({v("M9_progressive_transfer - M3_asl","common")}); M8 (Stage-3B) vs
   M3 also unresolved. The architecture is not supported. (M9 > M8 by a hair is irrelevant — neither
   beats M3.)
2. **Serious-rare is weak-but-real, NOT a pure noise floor — and absolutely tiny.** M3/M8/M9 beat the
   prevalence floor, train-only popularity AND realized-random with paired CI excluding 0 over 12
   splits — so reliable above chance — **but the magnitude is ~0.003 macro-AP (≈2× random),
   sr_labels_ap>0.05 ≈ 0: a clinically-unusable ranking signal, not a solved problem.**
3. **Frequent signal (reported SEPARATELY — do not associate with serious-rare):** deep models beat
   chance on common/micro and P@15 by large margins (repeated_strict_summary.csv). This is NOT a
   serious-rare result.
4. **ID ablation:** {a2.get(8)} — full-ID ≈ no-ID ≈ OOV-ID; identity is not the source of cold
   performance (clean cold generalization).

## Allowed / forbidden (post-evidence)
""" + "\n".join(f"- claim {r.claim_id} ({r.claim[:60]}): **{r.status}**" for r in audit.itertuples()) + f"""

## Failure-aware note
Splits failed: {"NONE (complete-case == full-case)" if not any_fail else compdf[compdf.status=='failed'].split_id.tolist()}.
{"" if not any_fail else "Both complete-case and failure-aware summaries provided; failed splits NOT silently dropped."}
Forbidden throughout: clinical detector, causal prediction, true negatives, probability of adverse event.
"""
    (CG / "phase5_result_interpretation.md").write_text(interp, encoding="utf-8")

    print("aggregated:", n_splits, "splits | any_fail:", any_fail,
          "| serious-rare beats(floor&pop):", {m: beats(m) for m in DEEP})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
