#!/usr/bin/env python
"""Driver: Section 0 (reproducibility) + Phase 0 (data gate, RQ1).

This is the entry point of the long-tail research pipeline. It:
  1. prints the reproducibility report (env, versions, seed, device)
  2. runs the Phase 0 data gate on the configured TwoSides source
  3. HALTS with a non-zero exit + remediation if the data is unfit

Run:
    python scripts/run_research_phase0.py
    python scripts/run_research_phase0.py --no-halt   # measure but don't raise
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi_risk_explorer.research.config import (
    ResearchConfig, set_global_seed, reproducibility_report,
)
from src.ddi_risk_explorer.research.phase0_data_gate import run_phase0, DataGateError
from src.ddi_risk_explorer.research.rq_report import new_answer, ThesisReport


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-halt", action="store_true",
                   help="Measure and report but do not raise on UNFIT verdict.")
    p.add_argument("--twosides-csv", type=str, default=None,
                   help="Override the TwoSides source path.")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()

    cfg = ResearchConfig()
    if args.twosides_csv:
        cfg.twosides_csv = Path(args.twosides_csv)
    cfg.ensure_dirs()
    set_global_seed(cfg.seed)

    print("=" * 74)
    print(" SECTION 0 — ENVIRONMENT & REPRODUCIBILITY")
    print("=" * 74)
    rep = reproducibility_report(cfg)
    for k, v in rep.items():
        print(f"  {k:18}: {v}")
    (cfg.reports_dir / "reproducibility.json").write_text(json.dumps(rep, indent=2))
    print()

    # --- Phase 0 gate ---
    try:
        card = run_phase0(cfg, halt_on_fail=not args.no_halt)
    except DataGateError as e:
        # The gate did its job: record the RQ1 answer (UNFIT) and stop the run.
        report = ThesisReport(
            title="Long-Tailed DDI Side-Effect Prediction — Evidence Report"
        )
        ans = new_answer(
            "RQ1",
            experiment="scripts/run_research_phase0.py -> phase0_data_gate.run_phase0",
            metrics=["n_rows", "n_unique_side_effects", "max_label_freq",
                     "unnamed_fraction", "name_map_coverage"],
            key_results={"verdict": "UNFIT", "halted": True},
            evidence_artifacts=[
                str(cfg.reports_dir / "phase0_data_card.json"),
                str(cfg.tables_dir / "phase0_checks.csv"),
            ],
            answer=("The configured TwoSides source is NOT fit for long-tail "
                    "research. The pipeline halted at Phase 0 by design — "
                    "see remediation in the data card."),
            limitations=("Cannot evaluate any downstream RQ until a "
                         "version-pinned, named, non-degenerate release is "
                         "supplied."),
            next_step=("Source Tatonetti/Stanford TWOSIDES or OnSIDES with a "
                       "persisted CUI->MedDRA map; re-run this gate."),
        )
        report.add(ans)
        report.save(cfg.reports_dir)
        print("\n!!! PIPELINE HALTED AT PHASE 0 !!!\n")
        print(str(e))
        print(f"\nEvidence report written to: {cfg.reports_dir/'thesis_report.md'}")
        return 2

    # If we get here the data passed — record the FIT answer and continue.
    print("\nPhase 0 PASSED — data is fit for long-tail research. "
          "Proceed to RQ2 (threshold sensitivity).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
