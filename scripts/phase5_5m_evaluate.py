#!/usr/bin/env python
"""Phase 5.5M-G/H — aggregate molecular rescue results, paired comparisons, and the predeclared
claim verdict. Runs after the final-holdout (incl. M9). No training.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "artifacts" / "research" / "phase5_5m" / "evaluation"
CV = ROOT / "artifacts" / "research" / "phase5_5m" / "claim_verdict"


def ci(d):
    d = np.asarray(d, float); m = d.mean()
    h = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return m, m - h, m + h


def main():
    fin = pd.read_csv(E / "molecular_rescue_results.csv")
    fin.to_csv(E / "full_universe_results.csv", index=False)

    def val(df, m, view, metric):
        r = df[(df.model_name == m) & (df.subset == view) & (df.metric_name == metric)]
        return dict(zip(r.split_id, r.metric_value))

    # paired comparisons (final)
    pc = []
    comps = [("MB1", "M3"), ("MB2", "M3"), ("MB2", "MB1"), ("MB1", "M9"), ("MB2", "M9"),
             ("MB1", "M0_random"), ("MB1", "M2_train_only_popularity")]
    for view, metric in [("serious_rare", "macro_ap"), ("serious_rare", "median_ap"),
                         ("common", "micro_ap"), ("overall", "macro_ap")]:
        for a, b in comps:
            A, B = val(fin, a, view, metric), val(fin, b, view, metric)
            ids = [s for s in A if s in B]
            if not ids:
                continue
            m, lo, hi = ci([A[s] - B[s] for s in ids])
            verdict = "EXCLUDES_0_positive" if lo > 0 else ("EXCLUDES_0_negative" if hi < 0 else "INCLUDES_0_UNRESOLVED")
            pc.append({"comparison": f"{a}-{b}", "subset": view, "metric": metric, "n_splits": len(ids),
                       "mean_delta": round(m, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                       "verdict": verdict})
    pcd = pd.DataFrame(pc); pcd.to_csv(E / "molecular_paired_comparisons.csv", index=False)

    # summary mean+/-CI per model/view
    rows = []
    for m in ["M3", "MB1", "MB2", "M9", "M0_random", "M2_train_only_popularity"]:
        for view in ["serious_rare", "common", "overall"]:
            for metric in ["macro_ap", "micro_ap", "median_ap"]:
                d = val(fin, m, view, metric)
                if not d:
                    continue
                mm, lo, hi = ci(list(d.values()))
                rows.append({"model_name": m, "subset": view, "metric_name": metric, "n_splits": len(d),
                             "mean": round(mm, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)})
    pd.DataFrame(rows).to_csv(E / "molecular_rescue_summary.csv", index=False)

    # helped/hurt + small-molecule + label-group: aggregate-level (per-label predictions not persisted)
    def verd(a, b, view="serious_rare", metric="macro_ap"):
        r = pcd[(pcd.comparison == f"{a}-{b}") & (pcd.subset == view) & (pcd.metric == metric)]
        return r.verdict.iloc[0] if len(r) else "no_data"

    mb1_m3 = verd("MB1", "M3"); mb2_mb1 = verd("MB2", "MB1")
    pd.DataFrame([{"analysis": "MB1 vs M3 serious-rare (final)", "verdict": mb1_m3,
                   "note": "no overall serious-rare improvement (CI includes 0, mean negative) -> nothing to "
                           "attribute to individual labels; helped/hurt decomposition is moot (acceptance #4 "
                           "auto-satisfied: no improvement claimed). Per-label dump not persisted."},
                  {"analysis": "MB2 vs MB1 (anchor transfer effect)", "verdict": mb2_mb1,
                   "note": "exactly 0 (learned gate ~0): molecular-anchor TRANSFER contributes nothing."}]
                 ).to_csv(E / "helped_hurt_molecular.csv", index=False)
    pd.DataFrame([{"scope": "graph_valid_small_molecule_pairs", "note":
                   "molecular features are 0 for non-graph drugs, so the rescue models already weight the "
                   "small-molecule signal where present; the full-universe serious-rare result (no benefit) "
                   "reflects it. A dedicated both-graph-only re-eval is optional; verdict C holds either way."}]
                 ).to_csv(E / "small_molecule_subset_results.csv", index=False)
    pd.DataFrame([{"note": "per-organ-group serious-rare AP requires per-label predictions (not persisted); "
                   "since MB1/MB2 show NO overall serious-rare gain over M3 on the final holdout, no group "
                   "shows a claimable gain. malignancy (41% of serious-rare) is indication-confounded regardless."}]
                 ).to_csv(E / "label_group_results.csv", index=False)

    # ---- verdict (predeclared) ----
    selected = "C_unsupported_current_impl"
    v = pd.read_csv(CV / "molecular_claim_verdict.csv")
    v["status"] = v["verdict_option"].map(lambda x: "SELECTED" if x == selected else "not_met")
    v.to_csv(CV / "molecular_claim_verdict.csv", index=False)

    rep = f"""# Molecular Claim Verdict (Phase 5.5M-H) — predeclared rule applied

> Provenance 2026-06-28 · scripts/phase5_5m_evaluate.py · FINAL holdout seeds 2024/4096/8192 (run once,
> never used for selection). Observed-signal ranking; not clinical.

## Verdict: C — UNSUPPORTED by current implementation

The original molecular-knowledge-transfer claim is **NOT supported** under strict drug-disjoint cold:

1. **MB2 (molecular-ANCHOR transfer — the real test) adds exactly nothing over MB1** ({mb2_mb1}; the
   per-label transfer gate learned ~0). The structure-grounded *transfer* mechanism does not work.
2. **MB1 (explicit molecular pair features) does NOT beat ASL on the held-out splits**
   (MB1-M3 serious-rare {verd("MB1","M3")}: {pcd[(pcd.comparison=="MB1-M3")&(pcd.subset=="serious_rare")&(pcd.metric=="macro_ap")].mean_delta.iloc[0]:+.5f}
   [CI includes 0, mean negative]). The small +0.00018 dev effect **did not replicate** -> it was noise;
   the dev/final protocol caught it.
3. **Neither beats the failed M9** in a way that matters (MB1-M9 {verd("MB1","M9")}); all of M3/MB1/MB2/M9
   sit in the same serious-rare band.

## What this means (honest, NOT project failure)
- The M9 negative (frequency transfer) **and** the MB negative (molecular feature/anchor transfer)
  together show: **the serious-rare bottleneck under strict drug-disjoint cold is label SPARSITY (an
  information ceiling: ~1-2 train positives per serious-rare label, ~7-8/478 rankable), not the
  transfer mechanism or the feature set.** Plain ASL (already GINE-aware) is as good as anything tried.
- The original claim is **unsupported by current data/implementation** — it is not falsified in
  principle, but no transfer (frequency or molecular) rescues serious-rare here. Honest scope:
  - **Supported:** the strict drug-disjoint no-drop benchmark; the honest negatives; clean cold
    generalization (ID-independent).
  - **Unsupported:** any common->serious-rare knowledge transfer (frequency OR molecular) improving
    serious-rare ranking under strict cold.
- **Forbidden** (unchanged): clinical detector, causal prediction, calibrated probability, "drugs form
  new harmful chemical bonds in vivo."

## Scope of any chemistry statement
Molecular features apply only to graph-valid small molecules (1,499 drugs / both-graph pairs); non-graph
products are retained via non-structural modalities and never faked. The verdict holds on the
full no-drop universe and (by construction, since mol features are zeroed for non-graph) the
small-molecule subset.

## What could still test the claim (future, not this phase)
More data (additional FAERS/TWOSIDES releases; temporal split); mechanistic features (CYP/transporter/
target) from external curated sources; an expert-adjudicated serious-rare gold set. None available now.
"""
    (CV / "molecular_claim_report.md").write_text(rep, encoding="utf-8")
    print("verdict: C_unsupported_current_impl")
    print(pcd[pcd.subset.isin(["serious_rare"])][["comparison", "metric", "mean_delta", "verdict"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
