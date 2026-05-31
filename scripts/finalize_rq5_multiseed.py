#!/usr/bin/env python
"""Append the multi-seed CI result to the persisted RQ5 answer.

build_thesis_report.py renders the RQ5 answer addendum INDEPENDENTLY of the
synthesis markdown, so the stale single-seed "DEPLOYABLE BASELINES UNCHANGED"
claim (written by finalize_rq5_stage3c.py) must be explicitly superseded here or
the regenerated report contradicts itself. No training; reads committed artifacts.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import load_all_answers, save_answer  # noqa: E402
RQ5 = ROOT / "artifacts" / "research" / "rq5"


def main() -> int:
    cfg = ResearchConfig()
    pw = {r["Metric"]: r for _, r in pd.read_csv(RQ5 / "rq5_multiseed_pairwise.csv").iterrows()}
    srr = pd.read_csv(RQ5 / "rq5_multiseed_serious_rare.csv")
    san = json.loads((RQ5 / "rq5_multiseed_sanity.json").read_text())
    man = json.loads((RQ5 / "rq5_multiseed_manifest.json").read_text())

    sr = pw["serious_rare_ap"]
    agg_3b = [m for m in ("common", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k")
              if pw[m]["Winner"] == "3B"]
    agg_unres = [m for m in ("common", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k")
                 if pw[m]["Winner"] == "unresolved"]
    flips = "FLIPS" in srr["Winner"].astype(str).values

    addendum = (
        "\n\n**Stage 4 — Multi-Seed Confidence Intervals (Stage 2 ASL vs Stage 3B, "
        f"{len(man['seeds'])} seeds).** Both serious contenders retrained on seeds "
        f"{man['seeds']} under ONE fixed protocol: fixed cold-drug split, fixed label bands, "
        "unified evaluation (per-label AP once; 'absent' kept as a separate untrainable band, "
        "not folded into extreme; serious-rare = severity in {serious,severe,fatal} AND band in "
        "{rare,extreme}); only training/init randomness varies. Run-level sanity: clean="
        f"{san.get('clean')}, flags={san.get('flags') or 'none'}, no split/label drift, no loss "
        "explosions, no NaN/inf, predictions non-degenerate, all per-label AP files present. "
        "RESULT — the single-seed tradeoff is NOT robust. "
        f"Serious-rare paired Δ(3B−ASL)={sr['Delta_mean']} ± {sr['Delta_CI_halfwidth']} "
        "(95% CI includes 0); rare and extreme paired CIs also include 0; serious-rare seed "
        f"winners {'FLIP (3B 4 / ASL 1)' if flips else 'do not flip'}. Per the locked decision "
        "rule (winners flip OR CIs overlap → unresolved), **ASL-vs-3B clinical-tail "
        "(serious-rare/rare/extreme) superiority is STATISTICALLY UNRESOLVED**; 3B's higher "
        "serious-rare mean is inflated by one high-variance seed (1000: 0.0031 vs its own "
        "0.0007–0.0018) with per-seed margins at the noise floor. Aggregate, reported "
        f"SEPARATELY: 3B is significantly better on {', '.join(agg_3b) or 'none'} (paired CI "
        f"excludes 0) but NOT on {', '.join(agg_unres) or 'none'} (unresolved; micro "
        "point-estimate leans ASL, 0.3249 vs 0.3105). **SUPERSEDES the earlier "
        "single-seed claim 'DEPLOYABLE BASELINES UNCHANGED: single-head ASL remains best on the "
        "serious-rare clinical priority; Stage 3B remains best aggregate':** ASL is best on "
        "serious-rare is NOT seed-stable, and 3B-best-micro/Recall@15 is NOT seed-stable. "
        "Retained on the evidence: ASL = CONSERVATIVE clinical-tail baseline (kept on STABILITY "
        "grounds — serious-rare std 0.0002 vs 3B 0.0010, not on proven superiority); 3B = best "
        "AGGREGATE architecture only where the win survives seeds (common, Precision@15). No "
        "aggregate result implies clinical-tail superiority and vice-versa. "
        "See rq5_multiseed_summary.csv, rq5_multiseed_pairwise.csv, rq5_multiseed_stability.csv, "
        "rq5_multiseed_serious_rare.csv, rq5_multiseed_manifest.json, rq5_multiseed_sanity.json, "
        "and per-seed rq5_multiseed_perlabel_ap_{ASL,3B}_{seed}.csv.")

    answers = {a.rq_id: a for a in load_all_answers(cfg.reports_dir)}
    rq5 = answers["RQ5"]
    rq5.addendum = (rq5.addendum or "") + addendum
    rq5.next_step = (
        "Multi-seed CIs answered the ASL-vs-3B stability question: clinical-tail superiority is "
        "statistically UNRESOLVED at the frozen-feature/head level; 3B's aggregate edge survives "
        "only on common + Precision@15. The next levers are NOT more head/loss/seed tweaks but: "
        "(a) rich clinical label semantics (biomedical encoder over MedDRA definitions/relations), "
        "(b) unfreezing/fine-tuning the GINE encoder, (c) calibration + thresholding for "
        "serious-rare alerts. Pending user review before any new modeling.")
    save_answer(rq5, cfg.reports_dir)
    print("RQ5 answer updated with multi-seed addendum.")
    print(f"  serious-rare delta(3B-ASL)={sr['Delta_mean']} +/- {sr['Delta_CI_halfwidth']} ({sr['Winner']})")
    print(f"  aggregate 3B-significant: {agg_3b or 'none'} | unresolved: {agg_unres or 'none'}")
    print(f"  serious-rare winners flip: {flips}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
