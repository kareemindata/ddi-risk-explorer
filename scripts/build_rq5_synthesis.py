#!/usr/bin/env python
"""Build the final RQ5 Stage 1-3 synthesis (parts A-G) from committed metrics.
Writes reports/rq5_synthesis.md; build_thesis_report.py embeds it. No training."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
RQ5 = ROOT / "artifacts" / "research" / "rq5"


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def main() -> int:
    cfg = ResearchConfig()
    full = json.loads((RQ5 / "rq5_full_metrics.json").read_text())["results"]
    s3a = json.loads((RQ5 / "rq5_stage3a_metrics.json").read_text())["metrics"]
    s3b = json.loads((RQ5 / "rq5_stage3b_metrics.json").read_text())["metrics"]
    s3c = json.loads((RQ5 / "rq5_stage3c_metrics.json").read_text())["metrics"]

    def fb(arm, band):
        v = full[arm]["per_band_ap"].get(band)
        return None if v is None else float(v)

    # canonical per-stage tuple: (common, rare, serious_rare, macro, micro)
    rows = [
        ("Stage 1 — full no-graph (B, BCE)", fb("B_fulldata_id_name_cat", "common"),
         fb("B_fulldata_id_name_cat", "rare"), full["B_fulldata_id_name_cat"]["serious_rare_ap"],
         full["B_fulldata_id_name_cat"]["macro_ap"], full["B_fulldata_id_name_cat"]["micro_ap"]),
        ("Stage 1 — full hybrid (C, BCE)", fb("C_fulldata_hybrid", "common"),
         fb("C_fulldata_hybrid", "rare"), full["C_fulldata_hybrid"]["serious_rare_ap"],
         full["C_fulldata_hybrid"]["macro_ap"], full["C_fulldata_hybrid"]["micro_ap"]),
        ("Stage 2 — single-head ASL (E)", fb("E_fulldata_hybrid_asl", "common"),
         fb("E_fulldata_hybrid_asl", "rare"), full["E_fulldata_hybrid_asl"]["serious_rare_ap"],
         full["E_fulldata_hybrid_asl"]["macro_ap"], full["E_fulldata_hybrid_asl"]["micro_ap"]),
        ("Stage 3A — stratified scratch", s3a["common"], s3a["rare"], s3a["serious_rare_ap"],
         s3a["macro_ap"], s3a["micro_ap"]),
        ("Stage 3B — stratified TRANSFER", s3b["common"], s3b["rare"], s3b["serious_rare_ap"],
         s3b["macro_ap"], s3b["micro_ap"]),
        ("Stage 3C — transfer + lexical semantics", s3c["common"], s3c["rare"],
         s3c["serious_rare_ap"], s3c["macro_ap"], s3c["micro_ap"]),
    ]

    md = ["## RQ5 — Final Stage 1-3 Synthesis (full-data, multi-modal, no pair removed)\n"]

    # A. timeline
    md.append("### A. Evidence timeline (cold-drug; serious-rare = clinical priority)\n")
    md.append("| Stage | Common AUPRC | Rare AUPRC | Serious-Rare AUPRC | Macro AUPRC | Micro AUPRC |")
    md.append("|---|---|---|---|---|---|")
    for name, c, r, sr, ma, mi in rows:
        md.append(f"| {name} | {f4(c)} | {f4(r)} | {f4(sr)} | {f4(ma)} | {f4(mi)} |")
    md.append("")

    # B. decision table
    md.append("### B. Model decision table\n")
    md.append("| Model | Main finding | Strength | Weakness | Status |")
    md.append("|---|---|---|---|---|")
    decision = [
        ("Threshold-delete (freq>=200)", "deletes 58-63% of labels incl. the entire tail",
         "high common-band macro on the kept slice", "cannot predict any deleted tail label; label-space narrowing",
         "REFERENCE only"),
        ("Graph-only (two-graph pairs)", "drops 25.5% of pairs; worse than full hybrid",
         "pure structure signal", "loses coverage + tail labels; never the main system",
         "ABLATION only"),
        ("Full no-graph (id/name/cat, BCE)", "full-data feasible without graphs",
         "proves no-drop is possible", "weaker than hybrid; BCE ignores imbalance", "superseded"),
        ("Full hybrid (BCE)", "graphs help where available, no pair dropped",
         "best BCE common/micro", "BCE ignores tail imbalance", "superseded by ASL"),
        ("Weighted-BCE", "inverse-freq weighting over-aggressive",
         "tries to upweight tail", "micro/precision/recall COLLAPSE (unstable)", "REJECTED (unstable)"),
        ("Focal", "stable, common-favouring",
         "best common/macro among Stage-2 losses", "tail below ASL", "sensitivity arm"),
        ("Distribution-Balanced", "stable but modest tail lift",
         "stable", "behind ASL on serious-rare/rare", "not selected"),
        ("Single-head ASL", "best on the serious-rare CLINICAL PRIORITY",
         "best serious-rare + rare/extreme band AUPRC; stable", "common slightly below hybrid; absolute AUPRC low",
         "**DEPLOYABLE clinical-tail baseline**"),
        ("Stratified scratch heads", "stratification ALONE insufficient",
         "stable, decoupled", "rare/extreme heads STARVED of positive signal -> worse than ASL",
         "REJECTED (under-signaled)"),
        ("Transfer-init stratified heads", "transfer recovers the scratch signal (4-5x)",
         "**best aggregate** (macro/micro/common/R@15/P@15); no collapse; bias-leak-proof",
         "still slightly behind ASL on serious-rare/rare band AUPRC", "**BEST AGGREGATE architecture**"),
        ("+ Lexical label semantics", "lexical name semantics WIDENS the tail gap",
         "helps a minority with lexical-clinical relatives", "couples labels to lexical false-friends; tail HURT (275 helped / 546 hurt)",
         "REJECTED (lexical insufficient)"),
    ]
    for r in decision:
        md.append("| " + " | ".join(r) + " |")
    md.append("")

    # C. statuses
    md.append("### C. Final recommended model statuses\n")
    md.append("- **Clinical-tail baseline (deployable):** Stage 2 single-head ASL — best serious-rare + rare band AUPRC.\n"
              "- **Best aggregate architecture:** Stage 3B transfer-initialized stratified heads — best macro/micro/common/Recall@15/Precision@15, but slightly behind ASL on serious-rare/rare.\n"
              "- **Rejected variants:** Stage 3A scratch heads (under-signaled), Stage 3C lexical semantics (tail-harmful), weighted-BCE (unstable), graph-only (ablation), threshold-delete (label-space narrowing).\n"
              "- **Future-work variants:** rich biomedical label semantics, encoder fine-tuning, multi-seed CIs.\n")

    # D + E
    md.append("### D. Final RQ5 question\n")
    md.append("> *Can we preserve the full TWOSIDES pair space and improve long-tail "
              "side-effect modeling without deleting rare or difficult medical data?*\n")
    md.append("### E. Final answer (conservative)\n")
    md.append(
        "- **Yes — full-data, no-drop modeling is feasible.** All 211,989 pairs and "
        "12,725 reachable labels are modeled; non-graph drugs (electrolytes, biologics, "
        "vaccines, combinations) are kept via id/name/category representations, not deleted.\n"
        "- **Imbalance-aware ASL substantially improves tail preservation over BCE** "
        f"(serious-rare {f4(full['E_fulldata_hybrid_asl']['serious_rare_ap'])} vs BCE "
        f"{f4(full['C_fulldata_hybrid']['serious_rare_ap'])}; rare {f4(fb('E_fulldata_hybrid_asl','rare'))} "
        f"vs {f4(fb('C_fulldata_hybrid','rare'))}).\n"
        "- **Transfer-initialized stratified heads improve aggregate performance and "
        "recover the failed scratch-head signal** (4-5x over scratch), becoming the best "
        "aggregate architecture.\n"
        "- **But the best serious-rare clinical-tail metric remains single-head ASL** — "
        "head stratification, even with transfer, does not beat it on the clinical priority.\n"
        "- **Lexical label-name semantics is insufficient and can WIDEN the tail gap** "
        "(net-harmful: 275 helped / 546 hurt among serious-rare labels).\n"
        "- **Richer biomedical label semantics and encoder fine-tuning are future work.**\n")

    # F. limitations
    md.append("### F. Limitations\n")
    md.append("- Single seed (no confidence intervals yet).\n"
              "- Frozen-feature / head-level experiments (encoder not fine-tuned).\n"
              "- Lexical-only label semantics (MedDRA names, no definitions).\n"
              "- No MedDRA definitions / ontology (UMLS) relations used.\n"
              "- No multi-seed confidence intervals — small tail differences are not yet significance-tested.\n"
              "- Low absolute AUPRC in the cold-drug setting (honest hard inductive split).\n"
              "- Serious-rare metrics are fragile: positives are extremely sparse (extreme band ~2 train positives/label).\n")

    # G. next levers
    md.append("### G. Next-lever recommendations\n")
    md.append("1. Multi-seed confidence intervals for Stage 2 ASL and Stage 3B (confirm the small tail/aggregate gaps).\n"
              "2. Rich clinical label semantics using MedDRA definitions / hierarchy / UMLS relations (replace lexical TF-IDF).\n"
              "3. Encoder fine-tuning (unfreeze the GINE encoder; current results are frozen-feature).\n"
              "4. Calibration + thresholding for serious-rare alerts (clinical decision support).\n"
              "5. Optional random-split confirmation for Stage 3B only if needed.\n")

    (cfg.reports_dir / "rq5_synthesis.md").write_text("\n".join(md), encoding="utf-8")
    print(f"RQ5 synthesis -> {cfg.reports_dir / 'rq5_synthesis.md'}")
    print("\n".join(md[:14]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
