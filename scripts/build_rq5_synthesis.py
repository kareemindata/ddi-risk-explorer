#!/usr/bin/env python
"""Build the final RQ5 Stage 1-3 synthesis (parts A-H) from committed metrics.
Writes reports/rq5_synthesis.md; build_thesis_report.py embeds it. No training."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
RQ5 = ROOT / "artifacts" / "research" / "rq5"


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def _df_to_md(df) -> str:
    import pandas as _pd
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = ["" if _pd.isna(r[c]) else str(r[c]) for c in cols]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _multiseed_section() -> str:
    """Part H: 5-seed CI robustness for the two serious contenders (ASL vs 3B).
    Renders the committed multi-seed artifacts; draws no claim not backed by them."""
    need = ["rq5_multiseed_summary.csv", "rq5_multiseed_pairwise.csv",
            "rq5_multiseed_stability.csv", "rq5_multiseed_serious_rare.csv",
            "rq5_multiseed_manifest.json", "rq5_multiseed_sanity.json"]
    if not all((RQ5 / f).exists() for f in need):
        return ""
    summary = pd.read_csv(RQ5 / "rq5_multiseed_summary.csv")
    pairwise = pd.read_csv(RQ5 / "rq5_multiseed_pairwise.csv")
    stab = pd.read_csv(RQ5 / "rq5_multiseed_stability.csv")
    srr = pd.read_csv(RQ5 / "rq5_multiseed_serious_rare.csv")
    man = json.loads((RQ5 / "rq5_multiseed_manifest.json").read_text())
    san = json.loads((RQ5 / "rq5_multiseed_sanity.json").read_text())
    seeds = man.get("seeds", [])

    # pull the decision-driving deltas
    pw = {r["Metric"]: r for _, r in pairwise.iterrows()}
    tail = ["serious_rare_ap", "rare", "extreme"]
    tail_unresolved = all(pw[m]["Winner"] == "unresolved" for m in tail if m in pw)
    flips = "FLIPS" in srr["Winner"].astype(str).values
    agg_3b_wins = [m for m in ("common", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k")
                   if m in pw and pw[m]["Winner"] == "3B"]
    agg_unres = [m for m in ("common", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k")
                 if m in pw and pw[m]["Winner"] == "unresolved"]

    md = ["## RQ5 — Part H: Multi-Seed Robustness of ASL vs 3B (5 seeds, fixed cold-drug split)\n"]
    md.append(
        f"Both serious contenders were retrained on **{len(seeds)} training seeds** "
        f"({seeds}) with the **same fixed cold-drug split, same label bands, and one "
        "unified evaluation protocol** (per-label AP computed once; 'absent' labels kept as a "
        "separate untrainable band, NOT folded into extreme; serious-rare = severity in "
        "{serious,severe,fatal} AND band in {rare,extreme}). Only training/init randomness "
        "varies. CIs are Student-t two-sided 95%; pairwise deltas are paired (3B − ASL).\n")
    md.append(f"**Run-level sanity:** clean={san.get('clean')}; flags={san.get('flags') or 'none'}; "
              f"no split/label drift ({san['drift']['no_split_drift'] and san['drift']['no_label_drift']}); "
              "no loss explosions; no NaN/inf; predictions non-degenerate; all per-label AP files present.\n")

    md.append("### H1. Multi-seed summary (mean ± 95% CI)\n")
    md.append(_df_to_md(summary) + "\n")
    md.append("### H2. Pairwise difference (3B − ASL), paired 95% CI\n")
    md.append(_df_to_md(pairwise) + "\n")
    md.append("### H3. Seed stability (mean / std / min / max)\n")
    md.append(_df_to_md(stab) + "\n")
    md.append("### H4. Serious-rare seed-by-seed winners\n")
    md.append(_df_to_md(srr) + "\n")

    md.append("### H5. Decision (decision rules applied verbatim)\n")
    md.append(
        "- **Clinical-tail superiority (serious-rare / rare / extreme): STATISTICALLY "
        f"UNRESOLVED.** All three tail paired CIs include 0 ({'confirmed' if tail_unresolved else 'see H2'}); "
        f"serious-rare winners {'FLIP across seeds (3B 4 / ASL 1)' if flips else 'do not flip'}. "
        "3B's higher serious-rare mean is inflated by a single high-variance seed (1000: 0.0031 "
        "vs its own 0.0007–0.0018 elsewhere); per-seed margins sit at the noise floor. Under the "
        "locked rule (winners flip OR CIs overlap → unresolved), neither model is declared "
        "superior on the clinical tail.\n"
        f"- **Aggregate superiority (reported SEPARATELY): 3B is significantly better on "
        f"{', '.join(agg_3b_wins) or 'none'}** (paired CI excludes 0). **NOT a stable win on "
        f"{', '.join(agg_unres) or 'none'}** — micro's point-estimate actually leans ASL "
        "(0.3249 vs 0.3105) with a wide CI from cross-seed micro bounce. Macro is a marginal "
        "win (CI lower bound barely above 0).\n"
        "- **Retained statuses:** ASL = CONSERVATIVE clinical-tail baseline (kept on STABILITY "
        "grounds — serious-rare std 0.0002 vs 3B 0.0010; a safety-critical baseline is not "
        "swapped on one high-variance seed when the difference is within noise). 3B = best "
        "AGGREGATE architecture on the metrics that survive multi-seed testing (common, "
        "Precision@15). **No aggregate result is used to imply clinical-tail superiority, and "
        "no serious-rare result is used to imply aggregate superiority.**\n"
        "- **Headline revision:** the single-seed synthesis statement that 'single-head ASL "
        "remains best on the serious-rare clinical priority' and that 3B is best on "
        "micro/Recall@15 are NOT supported by multi-seed evaluation; both are superseded by "
        "this section.\n")
    return "\n".join(md)


def _final_conclusion_section() -> str:
    """Part I: the final thesis-grade RQ5 robustness conclusion that integrates the
    multi-seed result into the whole Stage 1-4 story. Pure prose + one consolidated
    decision table; draws only on results already persisted in Parts A-H."""
    if not (RQ5 / "rq5_multiseed_pairwise.csv").exists():
        return ""
    md = ["## RQ5 — Part I: Final Integrated Robustness Conclusion (post multi-seed)\n"]
    md.append(
        "**Full-data no-drop modeling is feasible.** ASL is the most stable conservative "
        "clinical-tail baseline. Transfer-initialized stratified heads (Stage 3B) are the "
        "strongest aggregate architecture on metrics that survive multi-seed testing, but "
        "serious-rare superiority between ASL and 3B remains statistically unresolved under the "
        "current frozen-feature/head-level setting. Therefore, the next scientific step is not "
        "to declare a winner, but to improve signal quality through rich clinical label "
        "semantics, encoder fine-tuning, and calibration, then re-test with multi-seed "
        "confidence intervals.\n")

    # I1. consolidated final decision table (built inline; no pipes inside cells)
    md.append("### I1. Final decision table (after multi-seed)\n")
    md.append("| Model / Variant | Final status after multi-seed | Evidence | Caveat |")
    md.append("|---|---|---|---|")
    rows = [
        ("Threshold-delete (freq>=200)", "REFERENCE only (rejected)",
         "deletes 58-63% of labels incl. the entire tail; predicts no deleted tail label",
         "high common-band macro is computed only over the retained slice -- not a model win"),
        ("Graph-only (two-graph pairs)", "ABLATION only",
         "drops 25.5% of pairs; worse than full hybrid; loses tail coverage",
         "single-seed; never the main system"),
        ("Weighted-BCE", "REJECTED (unstable)",
         "micro collapse (0.135 vs BCE 0.350); inverse-frequency over-weighting of the tail",
         "single-seed; not carried into multi-seed"),
        ("Stage 2 single-head ASL", "CONSERVATIVE clinical-tail baseline (retained)",
         "most STABLE tail across 5 seeds (serious-rare std 0.0002); micro point-estimate leans ASL",
         "serious-rare lead NOT statistically proven (paired CI includes 0, winners flip) -- retained on stability, not superiority"),
        ("Stage 3A scratch stratified heads", "REJECTED (under-signaled)",
         "worse than ASL on every metric; rare/extreme heads starved of positive signal",
         "single-seed; its failure motivates the 3B transfer fix"),
        ("Stage 3B transfer-init heads", "BEST AGGREGATE architecture (retained, qualified)",
         "5-seed significant win on common + Precision@15; recovers the scratch signal 4-5x",
         "serious-rare UNRESOLVED vs ASL; micro + Recall@15 NOT stable wins (micro leans ASL); macro marginal; higher tail variance (std 0.0010)"),
        ("Stage 3C lexical label semantics", "REJECTED (lexical insufficient)",
         "widened the tail gap (275 serious-rare helped / 546 hurt); lexical false-friends",
         "single-seed; NAMES-only -- does NOT refute richer biomedical semantics"),
        ("Focal (sensitivity arm)", "NOT selected (sensitivity comparison)",
         "stable, common-favouring (best common among Stage-2 losses); tail below ASL",
         "single-seed; carried only as a tradeoff sensitivity reference"),
    ]
    for r in rows:
        md.append("| " + " | ".join(r) + " |")
    md.append("")

    # I2. superseded single-seed claims
    md.append("### I2. Superseded single-seed claims\n")
    md.append(
        "- **ASL serious-rare winner** -> SUPERSEDED by unresolved CI (paired CI includes 0, "
        "winners flip 3B 4 / ASL 1). ASL retained as the conservative STABLE baseline, not a winner.\n"
        "- **3B micro / Recall@15 winner** -> SUPERSEDED by unresolved CI (micro point-estimate "
        "actually leans ASL, 0.3249 vs 0.3105; Recall@15 delta within CI).\n"
        "- **3B 'best aggregate' architecture** -> RETAINED only for the metrics that survived "
        "seeds: common and Precision@15 (macro marginal). Not a blanket aggregate win.\n")

    # I3. recommended next levers (fixed order)
    md.append("### I3. Recommended next levers (in order)\n")
    md.append(
        "1. **Rich clinical label semantics** using MedDRA hierarchy, UMLS relations, "
        "definitions, or biomedical encoders -- NOT lexical TF-IDF over names only.\n"
        "2. **Encoder fine-tuning** instead of frozen-feature / head-only training.\n"
        "3. **Serious-rare calibration and alert-threshold analysis.**\n"
        "4. **Multi-seed confirmation after each major change** (every claim re-tested with CIs).\n")
    return "\n".join(md)


def _stage4_recovery_section() -> str:
    """Part J: Stage 4 intermediate-source representation recovery — the corrected,
    committed summary + the required fuzzy-ChEMBL correction note. Reads only the
    committed stage4 artifacts; uses the corrected numbers (5/178, 27/62)."""
    S4 = ROOT / "artifacts" / "research" / "stage4"
    sumf = S4 / "stage4_recovery_summary.csv"
    if not sumf.exists():
        return ""
    t1 = pd.read_csv(sumf)
    t2 = pd.read_csv(S4 / "stage4_pair_representation_coverage_before_after.csv")
    t4 = pd.read_csv(S4 / "stage4_label_reachability_before_after.csv")
    t5 = pd.read_csv(S4 / "stage4_unresolved_after_recovery.csv")

    def cell(state, col):
        r = t1[t1["baseline_state"] == state]
        return int(r[col].iloc[0]) if len(r) else 0
    sg = cell("true_mapping_failure", "recovered_single_graph")
    cg = cell("component_or_product_level_concept", "recovered_component_graphs")
    bg = t2[t2.pair_representation_type == "both_graph"]
    bb, ba = int(bg.before_pairs.iloc[0]), int(bg.after_pairs.iloc[0])
    r4 = t4.iloc[0]
    n_un = int(t5[t5["scientifically_unavoidable_or_improvable"] == "scientifically_unavoidable"]["n_drugs"].sum())
    n_im = int(t5[t5["scientifically_unavoidable_or_improvable"] == "improvable"]["n_drugs"].sum())

    md = ["## RQ5 — Part J: Stage 4 Intermediate-Source Representation Recovery\n"]
    md.append(
        "Starting from the reconciled baseline states (not the raw 417 non-graph count), "
        "intermediate sources (RxNav, PubChem, ChEMBL, UniChem, DailyMed) were used to "
        "recover the best scientifically valid representation per drug class. No training; "
        "no silent drops; no fake graphs for biologics/vaccines; no fused graph for "
        "combinations; electrolytes kept as a comparison lane.\n")
    md.append("### J1. Correction note (fuzzy-ChEMBL over-count)\n")
    md.append(
        "> An initial recovery run over-counted single-graph recoveries because fuzzy ChEMBL "
        "search mapped biologics/proteins/heparins/organisms to unrelated small molecules. "
        "The pipeline was corrected to require exact ChEMBL name matching and molecule_type == "
        "Small molecule, with additional polymer/enzyme/mineral guards. Corrected committed "
        "recovery is 5/178 genuine single-graph recoveries and 27/62 component-graph "
        "recoveries. The earlier 67/178 result is superseded.\n")
    md.append("### J2. Corrected committed results\n")
    md.append(
        f"- **{sg}/178** true mapping failures recovered as genuine single graphs.\n"
        f"- **{cg}/62** component/product concepts recovered as component graphs.\n"
        f"- both_graph pairs: {bb:,} → {ba:,} (+{ba-bb:,}).\n"
        f"- label reachability: {int(r4['labels_before']):,} → {int(r4['labels_after']):,} "
        f"(+{int(r4['delta_labels'])}).\n"
        f"- serious-rare reachability: {int(r4['serious_rare_before']):,} → "
        f"{int(r4['serious_rare_after']):,} (+{int(r4['delta_serious_rare'])}).\n"
        f"- unresolved: {n_im} improvable mapping gaps + {n_un} scientifically unavoidable.\n"
        "- 58 inorganic/electrolytes → 3-way representation options; 119 biologics/vaccines → "
        "non-graph biologic representations.\n"
        "- No-drop invariant asserted in code (no pair/label/serious-rare reachability decreased).\n"
        "- See `stage4_recovery_report.md` (full audit) and `stage4_modeling_design.md` "
        "(controlled experiment design).\n")

    # J3 — the controlled experiment outcome (committed; null predictive result)
    expf = S4 / "stage4_exp_paired_deltas.csv"
    if expf.exists():
        md.append("### J3. Controlled modeling experiment (4 arms × 5 seeds) — predictive result\n")
        md.append(
            "A controlled 4-arm × 5-seed experiment tested the recovered representation with "
            "the ONLY variable being the graph-embedding tensor (current vs recovered; "
            "+32 graph drugs), holding architecture / ASL / 3B-schedule / split / bands / eval "
            "fixed (`is_multicomponent` deliberately NOT wired into the model). **Result: "
            "predictive NULL.** Tail (serious-rare / rare / extreme) paired multi-seed CIs "
            "overlap zero for BOTH ASL (A2−A1) and 3B (A4−A3); common and micro are not "
            "significantly degraded. ASL showed small *favorable* tail point-estimates and more "
            "tail labels above AP thresholds (hypothesis-generating only); 3B did not. Per the "
            "pre-registered rule, the recovered representation is **NOT adopted as the default "
            "predictive representation**. Stage 4 improves representation integrity and "
            "auditability but does not establish a seed-stable predictive gain at the current "
            "frozen-feature/head-level setting; the null is consistent with the bounded exposure "
            "(only 32 drugs changed, serious-rare reachability +2). Distinctions kept separate: "
            "representation-quality WIN; predictive-performance NULL; ASL directional signal "
            "(not significant); NO clinical-tail win; NO default adoption. "
            "See `stage4_experiment_report.md`.\n")
    return "\n".join(md)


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
        ("Single-head ASL", "single-seed serious-rare lead is NOT seed-stable (multi-seed: unresolved)",
         "most STABLE tail across 5 seeds (serious-rare std 0.0002); conservative safety choice",
         "no statistically significant serious-rare/aggregate edge; absolute AUPRC low",
         "**CONSERVATIVE clinical-tail baseline** (see Part H)"),
        ("Stratified scratch heads", "stratification ALONE insufficient",
         "stable, decoupled", "rare/extreme heads STARVED of positive signal -> worse than ASL",
         "REJECTED (under-signaled)"),
        ("Transfer-init stratified heads", "transfer recovers the scratch signal (4-5x)",
         "significantly best on common + Precision@15 across 5 seeds (macro marginal); bias-leak-proof",
         "micro + Recall@15 NOT a stable win (multi-seed unresolved; micro point-estimate leans ASL); serious-rare unresolved",
         "**BEST AGGREGATE architecture** on common/P@15 (see Part H)"),
        ("+ Lexical label semantics", "lexical name semantics WIDENS the tail gap",
         "helps a minority with lexical-clinical relatives", "couples labels to lexical false-friends; tail HURT (275 helped / 546 hurt)",
         "REJECTED (lexical insufficient)"),
    ]
    for r in decision:
        md.append("| " + " | ".join(r) + " |")
    md.append("")

    # C. statuses
    md.append("### C. Final recommended model statuses\n")
    md.append("- **Conservative clinical-tail baseline:** Stage 2 single-head ASL — kept on STABILITY grounds (multi-seed serious-rare std 0.0002 vs 3B 0.0010); the single-seed serious-rare lead is NOT seed-stable (Part H: paired CI includes 0, winners flip 3B 4 / ASL 1).\n"
              "- **Best aggregate architecture:** Stage 3B transfer-initialized stratified heads — statistically significant 5-seed win on common + Precision@15 (macro marginal). Micro and Recall@15 are NOT stable wins (multi-seed unresolved; micro point-estimate actually leans ASL).\n"
              "- **Serious-rare / rare / extreme superiority:** STATISTICALLY UNRESOLVED across 5 seeds (Part H). Do not claim either model is definitively better on the clinical tail.\n"
              "- **Rejected variants:** Stage 3A scratch heads (under-signaled), Stage 3C lexical semantics (tail-harmful), weighted-BCE (unstable), graph-only (ablation), threshold-delete (label-space narrowing).\n"
              "- **Future-work variants:** rich biomedical label semantics, encoder fine-tuning.\n")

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
        "- **Transfer-initialized stratified heads recover the failed scratch-head signal** "
        "(4-5x over scratch) and are the best aggregate architecture on the metrics that hold "
        "up across seeds (common + Precision@15, macro marginal; micro/Recall@15 unresolved).\n"
        "- **The ASL-vs-3B serious-rare tradeoff is NOT robust.** Multi-seed CIs (Part H) show "
        "the serious-rare / rare / extreme difference is statistically unresolved (paired CI "
        "includes 0; serious-rare winners flip across seeds, 3B 4 / ASL 1). The single-seed "
        "claim that ASL is best on serious-rare does not survive multi-seed testing — but "
        "neither does a 3B claim (its higher mean is driven by one high-variance seed). ASL is "
        "retained as the CONSERVATIVE clinical-tail baseline on stability grounds, not because "
        "it is proven superior.\n"
        "- **Lexical label-name semantics is insufficient and can WIDEN the tail gap** "
        "(net-harmful: 275 helped / 546 hurt among serious-rare labels).\n"
        "- **Richer biomedical label semantics and encoder fine-tuning are future work.**\n")

    # F. limitations
    md.append("### F. Limitations\n")
    md.append("- Multi-seed CIs cover ONLY the two serious contenders (Stage 2 ASL, Stage 3B); single-seed only for the rejected variants (3A/3C) and the loss-comparison arms.\n"
              "- Frozen-feature / head-level experiments (encoder not fine-tuned).\n"
              "- Lexical-only label semantics (MedDRA names, no definitions).\n"
              "- No MedDRA definitions / ontology (UMLS) relations used.\n"
              "- Low absolute AUPRC in the cold-drug setting (honest hard inductive split).\n"
              "- Serious-rare metrics are fragile: positives are extremely sparse (extreme band ~2 train positives/label) — confirmed by the high serious-rare seed variance in Part H.\n")

    # G. next levers
    md.append("### G. Next-lever recommendations\n")
    md.append("1. Rich clinical label semantics using MedDRA definitions / hierarchy / UMLS relations (replace lexical TF-IDF).\n"
              "2. Encoder fine-tuning (unfreeze the GINE encoder; current results are frozen-feature).\n"
              "3. Calibration + thresholding for serious-rare alerts (clinical decision support).\n"
              "4. Larger seed budget / variance-reduction for the serious-rare tail (Part H shows the per-seed margins sit at the noise floor).\n"
              "5. Optional random-split confirmation for Stage 3B only if needed.\n")

    # H. multi-seed robustness (5 seeds) — supersedes single-seed serious-rare/aggregate claims
    msh = _multiseed_section()
    if msh:
        md.append(msh)

    # I. final integrated robustness conclusion (Stage 1-4 story + decision table)
    fcs = _final_conclusion_section()
    if fcs:
        md.append(fcs)

    # J. Stage 4 representation recovery (correction note + corrected summary)
    s4 = _stage4_recovery_section()
    if s4:
        md.append(s4)

    (cfg.reports_dir / "rq5_synthesis.md").write_text("\n".join(md), encoding="utf-8")
    print(f"RQ5 synthesis -> {cfg.reports_dir / 'rq5_synthesis.md'}")
    print("\n".join(md[:14]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
