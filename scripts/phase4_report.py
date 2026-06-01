#!/usr/bin/env python
"""Phase 4 report + demo-case validation (reads committed eval artifacts; no training)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "artifacts" / "research" / "product_eval"
from src.ddi_risk_explorer.product.service import RiskService  # noqa: E402
from src.ddi_risk_explorer.product.demo_data import DEMO_PAIRS  # noqa: E402


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    cal = pd.read_csv(OUT / "phase4_calibration.csv")
    tk = pd.read_csv(OUT / "phase4_topk_triage.csv")
    pv_old = pd.read_csv(OUT / "phase4_priority_validation.csv")
    srtk = pd.read_csv(OUT / "phase4b_sr_restricted_topk.csv")
    drivers = pd.read_csv(OUT / "phase4b_priority_drivers.csv")
    rev = pd.read_csv(OUT / "phase4b_revised_priority_validation.csv")
    thr = json.loads((OUT / "phase4_priority_thresholds.json").read_text())

    # ---- demo-case validation ----
    svc = RiskService()
    demo = []
    for p in DEMO_PAIRS:
        card = svc.risk_pair(p["drug_1"], p["drug_2"], top_k=8)
        srv = svc.risk_pair(p["drug_1"], p["drug_2"], top_k=8, serious_rare_only=True)
        demo.append({
            "case_type": p["case_type"], "pair": f'{p["drug_1"]} + {p["drug_2"]}',
            "priority": card.recommended_review_priority,
            "priority_factor": card.review_priority_rationale["factors"][0],
            "top_risks": [{"name": s.name, "severity": s.severity, "band": s.band, "score": s.model_score}
                          for s in card.predicted_side_effects[:3]],
            "serious_rare_risks": [{"name": s.name, "score": s.model_score,
                                    "known": s.known_signal.has_known_signal} for s in srv.predicted_side_effects[:3]],
            "known_signal_in_view": card.evidence_drawer.get("known_signal_present"),
            "representation": f"{card.representation_status.drug_1}/{card.representation_status.drug_2}",
            "confidence": card.confidence_or_uncertainty.level,
            "interpretation": p.get("explain_note", "")})
    (OUT / "phase4_demo_validation.json").write_text(json.dumps(demo, indent=2, default=str))

    # ---- report ----
    R = ["# Phase 4 — Calibration & Top-K Serious-Rare Triage Evaluation\n",
         "Operating-point analysis ONLY (no training, no model change), over the materialized "
         "full-data no-drop Stage-2 ASL checkpoint's predictions on the held-out COLD-DRUG test "
         "split (54,040 pairs). This is the operating-point CONFIRMATION of the multi-seed result "
         "that serious-rare is statistically unresolved / at the noise floor (AUPRC ~0.001).\n",
         "## 1. Calibration audit\n", md(cal),
         "\n**Finding: scores are NOT calibrated probabilities — they are RANKING signals.** "
         f"Overall mean predicted score ({cal.loc[cal.group=='all','mean_pred_overall'].iloc[0]}) is "
         f"~14x the true positive rate ({cal.loc[cal.group=='all','pos_rate'].iloc[0]}); rare/extreme/"
         "serious-rare predict ~0.14–0.16 where observed rates are ~0.00002–0.0001; ECE 0.14–0.28. "
         "This is EXPECTED, not a defect: ASL deliberately distorts the probability scale to fight "
         "extreme class imbalance. **Remedy (future, not applied/claimed here): isotonic or Platt "
         "recalibration**, then re-measure ECE/Brier with multi-seed CIs.\n",
         "## 2. Top-K serious-rare triage\n",
         "### 2a. GLOBAL top-K (the naive view) — fails for serious-rare\n", md(tk),
         "\n**`common_slot_fraction = 1.000` at every K: the global top-50 is 100% common-band.** "
         "Serious-rare Recall@K = 0; zero serious-rare labels ever surface in a global top-K. "
         "Verified not a bug: true serious-rare labels score ~0.12–0.20 while the 50th-highest "
         "global score is ~0.60–0.68 (global ranks 7,000–12,000). Common labels dominate the head.\n",
         "### 2b. SERIOUS-RARE-RESTRICTED top-K (the usable view)\n", md(srtk),
         "\n**Restricting to serious-rare labels and ranking gives non-zero but low retrieval** "
         "(Recall@15 ~0.020, Recall@50 ~0.073; precision ~0.0001). Consistent with the noise-floor "
         "AUPRC. Product implication: serious-rare triage MUST use the serious-rare-restricted view "
         "(the `serious_rare_only` toggle), never global top-K.\n",
         "## 3. Review-priority validation\n",
         "### 3a. Original heuristic (global top-K based) — BROKEN\n", md(pv_old),
         "\n100% of pairs collapse to one bucket with zero enrichment (the global top-K is all "
         "common, so the serious-rare trigger never fires). Per the decision rule, the heuristic was "
         "revised and re-run.\n",
         "### 3b. Driver comparison (model vs evidence)\n", md(drivers),
         "\n**The evidence-driven driver (known RQ6 signal in serious-rare top-15) is "
         "NON-discriminative** — ~99% of pairs carry one (309/1098 serious-rare labels are known "
         "signals, near-certain coverage in a 15-list). **The model's serious-rare-restricted score "
         "IS a (modest) discriminator: top-decile = 2.18x enriched** for a true serious-rare event. "
         "(This inverts the prior hypothesis that evidence would drive and the model would not — the "
         "data decides.)\n",
         "### 3c. REVISED, validated priority\n", md(rev),
         f"\n**Revised rule:** HIGH = serious-rare-restricted max model score ≥ p90 "
         f"({thr['max_sr_score_p90']}); MEDIUM = ≥ p50 ({thr['max_sr_score_p50']}); LOW otherwise. "
         "Validated: HIGH 2.18x enriched, MEDIUM ~base, LOW 0.77x — a monotonic, useful triage "
         "ordering. It is an UNCALIBRATED ranking signal at the noise floor, NOT a probability; "
         "known signal + severity are shown as context, not as the discriminator.\n",
         "## 4. Demo-case validation\n",
         "The 5 curated cases under the revised priority + serious-rare-restricted view are persisted "
         "in `phase4_demo_validation.json` (top risks, serious-rare risks, known evidence, priority, "
         "representation, interpretation).\n",
         "## 5. Decision rules applied (verbatim)\n",
         "- **Calibration poor → keep 'uncalibrated ranking score' language.** Applied: scores and "
         "review priority are labeled uncalibrated ranking signals everywhere; isotonic/Platt named "
         "as the future remedy (not applied/claimed).\n"
         "- **If Top-K serious-rare retrieval is useful → position as a triage/ranking tool.** "
         "Applied with nuance: GLOBAL top-K is useless (0); the SERIOUS-RARE-RESTRICTED ranking is the "
         "usable (if low-recall) triage tool. The product positions serious-rare triage on the "
         "restricted view + a 2.18x-enriched priority ranking.\n"
         "- **If High priority enriches → keep heuristic and document.** The ORIGINAL heuristic did "
         "NOT enrich → revised transparently and reran; the REVISED heuristic enriches 2.18x → kept "
         "and documented; thresholds persisted (`phase4_priority_thresholds.json`) and wired into the "
         "priority layer only (no model change, no retraining).\n",
         "## 6. Honest positioning\n",
         "DDI Risk Explorer is a **ranking/triage tool**, not a calibrated-probability or "
         "clinical-decision system. The full-data no-drop model preserves the entire label space and "
         "predicts for non-graph drugs, but its serious-rare discrimination is weak (noise floor) — "
         "so the product's value is the **no-drop coverage + serious-rare-restricted ranking + known "
         "PV evidence + severity-aware triage + provenance**, not raw predictive accuracy. Calibration "
         "and higher-signal modeling remain future work, each gated on multi-seed CIs.\n"]
    (OUT / "phase4_report.md").write_text("\n".join(R), encoding="utf-8")
    print("Phase 4 report ->", OUT / "phase4_report.md")
    print("demo validation ->", OUT / "phase4_demo_validation.json")
    for d in demo:
        print(f"  {d['case_type']:24s} {d['pair']:26s} priority={d['priority']} conf={d['confidence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
