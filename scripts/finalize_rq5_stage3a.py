#!/usr/bin/env python
"""Stage 3A finalization: delta table + AP-threshold counts + RQ5 report update.
Honest negative result -- stratification alone underperforms single-head ASL."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import load_all_answers, save_answer  # noqa: E402
RQ5 = ROOT / "artifacts" / "research" / "rq5"


def main() -> int:
    cfg = ResearchConfig()
    out = json.loads((RQ5 / "rq5_stage3a_metrics.json").read_text())
    met, base = out["metrics"], out["baseline_stage2_asl"]
    pl = pd.read_csv(RQ5 / "rq5_stage3a_perlabel_ap.csv")

    # delta table
    keys = ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap",
            "micro_ap", "recall_at_k", "precision_at_k"]
    drows = []
    for k in keys:
        s2, s3 = base[k], met[k]
        d = (s3 - s2) if (s2 is not None and s3 is not None) else None
        interp = ("better" if d and d > 0 else ("worse" if d and d < 0 else "~equal"))
        drows.append({"Metric": k, "Stage2_ASL": round(s2, 4) if s2 else s2,
                      "Stage3A": round(s3, 4) if s3 else s3,
                      "Delta": round(d, 4) if d is not None else None, "Interpretation": interp})
    pd.DataFrame(drows).to_csv(RQ5 / "rq5_stage3a_delta.csv", index=False)

    # AP threshold counts (rare/extreme + serious-rare)
    rare = pl[pl["band"].isin(["rare", "extreme"])]["ap"].dropna()
    srare = pl[(pl["band"].isin(["rare", "extreme"])) &
               (pl["severity"].isin(["serious", "severe", "fatal"]))]["ap"].dropna()
    thr = [0.001, 0.005, 0.01, 0.05]
    trows = [{"group": "rare+extreme", "n_labels": len(rare),
              **{f"AP>{t}": int((rare > t).sum()) for t in thr}},
             {"group": "serious-rare", "n_labels": len(srare),
              **{f"AP>{t}": int((srare > t).sum()) for t in thr}}]
    pd.DataFrame(trows).to_csv(RQ5 / "rq5_stage3a_ap_thresholds.csv", index=False)

    worse_all = all((met[k] - base[k]) < 0 for k in keys if base[k] is not None and met[k] is not None)
    verdict = (
        "Stage 3A (frequency-stratified PARALLEL heads + ASL) does NOT beat the "
        "Stage 2 single-head ASL baseline -- it is modestly WORSE on every metric "
        f"(serious-rare {met['serious_rare_ap']:.4f} vs {base['serious_rare_ap']:.4f}; "
        f"rare {met['rare']:.4f} vs {base['rare']:.4f}; macro {met['macro_ap']:.4f} vs "
        f"{base['macro_ap']:.4f}) while staying stable (no NaN, no collapse: common "
        f"0.93x, micro 0.99x of ASL). Per the locked rule this is NOT a failure of "
        "the long-tail idea -- it shows stratification ALONE is insufficient. "
        "Mechanism (from the signal analysis): the rare/extreme heads are STARVED of "
        "positive signal -- the extreme head must learn 3,711 labels from ~11,262 "
        "total train positives (median 2 per label). Splitting labels into dedicated "
        "per-band heads removes the implicit cross-label sharing a joint head "
        "provides, and there is too little per-band signal to train dedicated heads "
        "from scratch. This is exactly the motivation for Stage 3B transfer "
        "initialization: warm-start the starved rare/extreme heads from the trained "
        "common head's shared trunk so they do not learn from noise. Proceed to "
        "Stage 3B as the next lever (single-head ASL remains the current best "
        "deployable baseline until a stratified variant beats it).")

    answers = {a.rq_id: a for a in load_all_answers(cfg.reports_dir)}
    rq5 = answers["RQ5"]
    rq5.addendum = (rq5.addendum or "") + (
        "\n\n**Stage 3A — Frequency-Stratified Parallel Heads (ASL).** Full-data "
        "multi-modal system, all 211,989 pairs, shared representation, PARALLEL "
        "band heads (common/mid/rare/extreme) trained with per-band ASL (decoupling, "
        "not a cascade). Six sanity checks pass (no NaN/inf, no explosion, no "
        "all-positive behaviour, head-routing covers all 12,725 labels exactly once, "
        "bands from TRAIN prevalence only, no common/micro collapse). " + verdict +
        " See rq5_stage3a_vs_stage2.csv, rq5_stage3a_delta.csv, "
        "rq5_stage3a_ap_thresholds.csv, rq5_stage3a_perlabel_ap.csv.")
    rq5.next_step = ("Stage 3B: transfer-initialize the starved rare/extreme heads "
                     "from the common head's shared trunk (re-balanced classifier, "
                     "not blind copy); document mid/rare/extreme separately. Then "
                     "Stage 3C label semantics for the extreme tail.")
    save_answer(rq5, cfg.reports_dir)
    print(verdict)
    print("\nDelta table:\n" + pd.DataFrame(drows).to_string(index=False))
    print("\nAP thresholds:\n" + pd.DataFrame(trows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
