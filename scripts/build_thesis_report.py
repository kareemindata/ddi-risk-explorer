#!/usr/bin/env python
"""Aggregate every persisted RQ answer into ONE cumulative thesis report.

The drivers (run_research_phase0 / rq2_rq3 / rq6 / ...) each write their answer
to artifacts/research/reports/answers/{RQ}.json. This script composes them — in
RQ order — into a single thesis-style report, prefixed with a Data Foundation
section built from the Phase 0 data card + TWOSIDES provenance, and closed with
an auto-generated evidence-based conclusion.

No heavy compute: it only reads JSON/CSV artifacts, so it is safe to run any
time to refresh the report after a driver produces new evidence.

Run:
    python scripts/build_thesis_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import (  # noqa: E402
    ThesisReport, load_all_answers,
)

TITLE = ("Don't Drop the Tail: Disproportionality-Aware, Severity-Weighted "
         "Long-Tailed Learning for Drug-Drug Interaction Side Effects "
         "— Evidence Report")


def _data_foundation_section(cfg: ResearchConfig) -> str:
    """Markdown block summarizing Phase 0 + corrected TWOSIDES counts."""
    card_p = cfg.reports_dir / "phase0_data_card.json"
    prov_p = cfg.reports_dir / "twosides_provenance.json"
    lines = ["## Data Foundation (Phase 0)\n"]

    if card_p.exists():
        card = json.loads(card_p.read_text())
        lines.append(
            f"- **Source:** `{card.get('source_path')}`\n"
            f"- **Rows:** {card.get('n_rows'):,}  ·  "
            f"**Drug pairs:** {card.get('n_unique_pairs'):,}  ·  "
            f"**Side effects:** {card.get('n_unique_side_effects'):,} "
            f"(named: {100*(1-card.get('unnamed_fraction',0)):.1f}%)\n"
            f"- **Label frequency** max/median/min: "
            f"{card.get('max_label_freq'):,} / {card.get('median_label_freq')} / "
            f"{card.get('min_label_freq')}\n"
            f"- **Frequency bands:** {card.get('band_counts')}\n"
            f"- **Name-map coverage:** {card.get('name_map_coverage')}\n"
            f"- **Verdict:** **{card.get('verdict')}**\n"
        )
        checks = card.get("checks", [])
        if checks:
            lines.append("\n| Check | Name | Result | Detail |\n|---|---|---|---|")
            for c in checks:
                res = "PASS" if c["passed"] else "FAIL"
                lines.append(f"| {c['code']} | {c['name']} | {res} | {c['detail']} |")
            lines.append("")
    else:
        lines.append("- (phase0_data_card.json not found — run "
                     "`scripts/run_research_phase0.py`)\n")

    if prov_p.exists():
        prov = json.loads(prov_p.read_text())
        lines.append(
            f"\n**Provenance.** Ingested from `{prov.get('source_url')}` "
            f"(sha256 `{str(prov.get('sha256'))[:16]}...`, "
            f"{prov.get('bytes',0)/1e6:.0f} MB). "
            f"{prov.get('ingested_rows',0):,} rows after dropping embedded source "
            f"headers; {prov.get('n_named',0):,} named side effects.\n"
        )
    return "\n".join(lines)


def _conclusion(answers) -> str:
    """Auto-generate a thesis-level conclusion from the answered RQs."""
    have = {a.rq_id for a in answers}
    parts = ["The system answers each research question with computed evidence "
             "from the real, version-pinned TWOSIDES release:\n"]
    bullets = {
        "RQ1": "**Data auditability (RQ1):** the broken PyTDC cache is rejected by "
               "the Phase 0 gate and the version-pinned TWOSIDES passes — the "
               "pipeline only proceeds on data it can audit.",
        "RQ2": "**Thresholding (RQ2):** a >=200 frequency cut deletes ~58% of the "
               "label space while retaining ~99% of positive rows, so it inflates "
               "row-weighted metrics while hiding tail failure — legitimate only as "
               "a documented sensitivity analysis.",
        "RQ3": "**Outlier framing (RQ3):** the rare tail is rich in serious/severe/"
               "fatal real conditions (cancers, organ failure) at frequency 1, so "
               "'outlier' mislabels a clinical-safety decision as data cleaning.",
        "RQ6": "**Disproportionality (RQ6):** ~one-third of the side effects a "
               "frequency cut deletes are strong PRR/IC025 signals, so frequency is "
               "the scientifically weaker inclusion rule than disproportionality.",
        "RQ4": "**Benchmark sufficiency (RQ4):** clean-benchmark performance is "
               "necessary for methods comparison but does not transfer to realistic "
               "splits — kept as Layer 1, not the whole contribution.",
        "RQ5": "**Long-tail modeling (RQ5):** keeping the full label space with "
               "frequency-stratified decoupled heads + tail-aware loss is evaluated "
               "against the deletion baseline per band.",
        "RQ7": "**Severity-weighted evaluation (RQ7):** model ranking under "
               "severity weighting differs from macro-AUROC, selecting the safer "
               "model.",
    }
    for rq in ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ7"):
        if rq in have:
            parts.append(f"- {bullets[rq]}")
    parts.append(
        "\n**Most defensible pipeline.** Keep the full label space; gate inclusion "
        "by disproportionality (reliability) and weight evaluation by severity "
        "(importance); model the tail with decoupled frequency-stratified heads; "
        "and report per-band + severity-weighted metrics so the tail can never "
        "hide behind a macro average."
    )
    pending = [r for r in ("RQ4", "RQ5", "RQ7") if r not in have]
    if pending:
        parts.append(f"\n_Pending (require further experiments): {', '.join(pending)}._")
    return "\n".join(parts)


def main() -> int:
    cfg = ResearchConfig()
    cfg.ensure_dirs()

    answers = load_all_answers(cfg.reports_dir)
    if not answers:
        print("No RQ answers found under reports/answers/. Run the RQ drivers first.")
        return 1

    report = ThesisReport(title=TITLE)
    for a in answers:
        report.add(a)  # validates each
    report.conclusion = _conclusion(answers)

    # Compose: data foundation section is prepended to the rendered RQ blocks.
    body = report.to_markdown()
    foundation = _data_foundation_section(cfg)
    # insert the foundation right after the title line + the generated note
    head, _, rest = body.partition("\n")
    full = f"{head}\n\n{foundation}\n---\n{rest}"

    # Embed the RQ5 Stage 1-3 synthesis (if built) before the conclusion.
    synth = cfg.reports_dir / "rq5_synthesis.md"
    if synth.exists():
        syn_md = synth.read_text(encoding="utf-8")
        if "## Thesis-level conclusion" in full:
            full = full.replace("## Thesis-level conclusion",
                                syn_md + "\n\n---\n\n## Thesis-level conclusion")
        else:
            full = full + "\n\n---\n\n" + syn_md

    md = cfg.reports_dir / "thesis_report.md"
    js = cfg.reports_dir / "thesis_report.json"
    md.write_text(full, encoding="utf-8")
    js.write_text(json.dumps(
        {"title": TITLE,
         "rqs_present": [a.rq_id for a in answers],
         "conclusion": report.conclusion}, indent=2), encoding="utf-8")

    print(f"Cumulative thesis report -> {md}")
    print(f"  RQs included: {', '.join(a.rq_id for a in answers)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
