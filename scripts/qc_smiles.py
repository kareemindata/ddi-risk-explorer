#!/usr/bin/env python
"""SMILES QC gate — scopes the GRAPH BRANCH ONLY (does NOT halt full RQ5).

IMPORTANT (full-data RQ5): this gate measures the quality + coverage of the
molecular-GRAPH branch. It does NOT remove any pair from the RQ5 system. Under
the full-data multi-modal design, drugs without a valid molecular graph
(inorganic electrolytes, biologics, vaccines, fixed-dose combinations,
unresolved small molecules) are NOT discarded -- they are routed through the
id / name-text / category branches. So a 'FAIL' here only means the graph branch
covers fewer pairs than the bar; the full RQ5 dataset still includes all 211,989
pairs (see scripts/prep_rq5_fulldata.py). The gate's verdict is graph-branch
documentation, never a halt of the full system.

Validates the raw RxNorm->SMILES mapping with RDKit, strips salts, excludes
combinations/biologics/invalids (each with a reason + count), canonicalizes,
detects duplicate structures, recomputes graph-branch coverage on the VALIDATED
set, and updates the mapping provenance with raw-vs-validated coverage.

Run:
    python scripts/qc_smiles.py --pair-coverage
    python scripts/qc_smiles.py --pair-coverage --no-halt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research import drug_resolver as DR  # noqa: E402
from src.ddi_risk_explorer.research import smiles_qc as QC  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("qc_smiles")

SMILES_MAP = ROOT / "data" / "drug_smiles_map.csv"
VALIDATED = ROOT / "data" / "drug_smiles_map_validated.csv"
INVALID = ROOT / "data" / "invalid_smiles.csv"
AMBIGUOUS = ROOT / "data" / "ambiguous_mappings.csv"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pair-coverage", action="store_true")
    p.add_argument("--no-halt", action="store_true")
    args = p.parse_args()

    cfg = ResearchConfig()
    cfg.ensure_dirs()
    gate = QC.ValidatedGateConfig()

    if not SMILES_MAP.exists():
        print(f"ERROR: {SMILES_MAP} missing. Run scripts/resolve_drug_structures.py first.")
        return 1
    mapped = pd.read_csv(SMILES_MAP, dtype={"rxnorm_id": str})
    n_raw = len(mapped)

    # ---- RDKit QC ----
    res = QC.run_qc(mapped)
    res.validated.to_csv(VALIDATED, index=False)
    res.invalid.to_csv(INVALID, index=False)
    res.ambiguous.to_csv(AMBIGUOUS, index=False)

    print("\n" + "=" * 72)
    print(" SMILES QC GATE (RDKit)")
    print("=" * 72)
    print(f"  input mapped drugs       : {res.stats['n_input']:,}")
    print(f"  valid (RDKit-parsed)     : {res.stats['n_valid']:,}")
    print(f"  invalid / excluded       : {res.stats['n_invalid']:,}")
    print(f"  excluded by reason       : {res.stats['invalid_by_reason']}")
    print(f"  salts stripped to parent : {res.stats['n_mixtures_kept_as_salt']:,}")
    print(f"  duplicate structures     : {res.stats['n_duplicate_structures']:,} "
          f"(different RxNorm ids -> same canonical SMILES)")

    # ---- recompute coverage on the VALIDATED set ----
    inv_path = ROOT / "data" / "drug_inventory.csv"
    inventory = pd.read_csv(inv_path, dtype={"rxnorm_id": str})
    n_drugs_total = len(inventory)
    n_validated = len(res.validated)
    drug_cov = n_validated / max(n_drugs_total, 1)
    pw_cov = float(res.validated["n_pair_rows"].sum()
                   / max(inventory["n_pair_rows"].sum(), 1))

    # ---- encodability scope boundary (explicit, no silent drops) ----
    resolved_ids = set(res.validated["rxnorm_id"].astype(str))
    failures_df = pd.read_csv(ROOT / "data" / "drug_resolution_failures.csv",
                              dtype={"rxnorm_id": str}) \
        if (ROOT / "data" / "drug_resolution_failures.csv").exists() else None
    enc = DR.classify_encodability(resolved_ids, failures_df, res.invalid)
    # persist the per-drug encodability classification
    cls_rows = []
    for rid in enc["resolved"]:
        cls_rows.append({"rxnorm_id": rid, "class": "resolved"})
    for rid in enc["encodable_unmapped"]:
        cls_rows.append({"rxnorm_id": rid, "class": "encodable_unmapped"})
    for rid in enc["unencodable"]:
        cls_rows.append({"rxnorm_id": rid, "class": "unencodable"})
    enc_df = pd.DataFrame(cls_rows).merge(
        inventory[["rxnorm_id", "name", "n_pair_rows"]], on="rxnorm_id", how="left")
    enc_df.sort_values("n_pair_rows", ascending=False).to_csv(
        ROOT / "data" / "drug_encodability.csv", index=False)

    pair_cov = None          # vs encodable (the gated metric)
    pair_cov_all = None      # vs all pairs (reported for transparency)
    dual = None
    if args.pair_coverage:
        log.info("streaming clean CSV for dual-denominator pair coverage ...")
        dual = DR.compute_pair_coverage_dual(
            cfg.twosides_csv, resolved_ids, enc["encodable"])
        pair_cov = dual["coverage_vs_encodable"]
        pair_cov_all = dual["coverage_vs_all"]

    print(f"\n  VALIDATED drug coverage   : {n_validated:,}/{n_drugs_total:,} "
          f"({drug_cov:.1%})")
    print(f"  VALIDATED usage-weighted  : {pw_cov:.1%}")
    print(f"  drug classes              : resolved={len(enc['resolved'])}, "
          f"encodable_unmapped={len(enc['encodable_unmapped'])}, "
          f"unencodable={len(enc['unencodable'])}")
    if dual is not None:
        print(f"  pair coverage vs ALL      : {dual['resolved_pairs']:,}/"
              f"{dual['total_pairs']:,} ({pair_cov_all:.1%})")
        print(f"  pair coverage vs ENCODABLE : {dual['resolved_pairs']:,}/"
              f"{dual['encodable_pairs']:,} ({pair_cov:.1%})  <-- GATED METRIC")
        print(f"  un-encodable pairs (scope) : {dual['unencodable_pairs']:,} "
              f"({dual['unencodable_pairs']/max(dual['total_pairs'],1):.1%})")

    checks = {
        "validated_drug_coverage>=min": drug_cov >= gate.min_validated_drug_coverage,
        "validated_pairweighted>=min": pw_cov >= gate.min_validated_pairweighted_coverage,
    }
    if pair_cov is not None:
        checks["validated_encodable_pair_coverage>=min"] = \
            pair_cov >= gate.min_validated_pair_coverage
    verdict = "PASS" if all(checks.values()) else "FAIL"
    print(f"\n  GATE checks               : {checks}")
    print(f"  VERDICT                   : {verdict}")
    print("=" * 72)

    # ---- update provenance with raw + validated coverage ----
    prov_path = cfg.reports_dir / "drug_mapping_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov["validated_qc"] = {
        "qc_config": asdict(QC.QCConfig()),
        "gate_config": asdict(gate),
        "stats": res.stats,
        "validated_drug_coverage": drug_cov,
        "validated_pairweighted_coverage": pw_cov,
        "drug_classes": {k: len(v) for k, v in enc.items() if k != "encodable"},
        "pair_coverage_vs_all": pair_cov_all,
        "pair_coverage_vs_encodable": pair_cov,
        "dual_pair_counts": dual,
        "gated_metric": "pair_coverage_vs_encodable",
        "artifacts": {"validated": str(VALIDATED), "invalid": str(INVALID),
                      "ambiguous": str(AMBIGUOUS),
                      "encodability": str(ROOT / "data" / "drug_encodability.csv")},
        "verdict": verdict,
    }
    prov_path.write_text(json.dumps(prov, indent=2, default=str))

    if verdict == "PASS" or args.no_halt:
        save_answer(new_answer(
            "RQ5",
            experiment="scripts/qc_smiles.py -> RDKit validate+canonicalize the "
                       "RxNorm->SMILES mapping; recompute validated coverage",
            metrics=["validated_drug_coverage", "validated_pairweighted_coverage",
                     "pair_coverage_vs_encodable", "pair_coverage_vs_all",
                     "n_invalid"],
            key_results={
                "raw_mapped_drugs": n_raw,
                "validated_drugs": n_validated,
                "invalid_excluded": res.stats["n_invalid"],
                "invalid_by_reason": res.stats["invalid_by_reason"],
                "drug_classes": {k: len(v) for k, v in enc.items() if k != "encodable"},
                "validated_drug_coverage": round(drug_cov, 4),
                "validated_pairweighted_coverage": round(pw_cov, 4),
                "pair_coverage_vs_all": (round(pair_cov_all, 4)
                                         if pair_cov_all is not None else None),
                "pair_coverage_vs_encodable": (round(pair_cov, 4)
                                               if pair_cov is not None else None),
                "unencodable_pairs": (dual["unencodable_pairs"] if dual else None),
                "qc_gate_verdict": verdict,
            },
            evidence_artifacts=[str(VALIDATED), str(INVALID), str(AMBIGUOUS),
                                str(ROOT / "data" / "drug_encodability.csv"),
                                str(prov_path)],
            answer=("After RDKit validation, "
                    f"{n_validated:,}/{n_raw:,} resolved drugs survive QC "
                    f"({res.stats['n_invalid']:,} excluded: "
                    f"{res.stats['invalid_by_reason']}). Drug structure coverage "
                    f"is gated against the GRAPH-ENCODABLE pair universe (a "
                    f"structure-based GNN cannot represent inorganic electrolytes, "
                    f"biologics, vaccines, or fixed-dose combinations -- "
                    f"{len(enc['unencodable'])} drugs / "
                    + (f"{dual['unencodable_pairs']:,} pairs " if dual else "")
                    + f"are an explicit documented scope boundary). Coverage: "
                    f"{drug_cov:.1%} drugs / {pw_cov:.1%} usage-weighted"
                    + (f" / {pair_cov:.1%} of encodable pairs "
                       f"({pair_cov_all:.1%} of all pairs)" if pair_cov is not None else "")
                    + f". QC gate: {verdict}. Salts stripped to parent; nothing "
                    "dropped without a reason and a count."),
            limitations="MW-based biologic cutoff and combination heuristic are "
                        "approximate; a curated salt/parent dictionary would refine "
                        "edge cases.",
            next_step="Build the RQ5 modeling dataset on the validated, "
                      "pair-covered subset (scripts/build_rq5_dataset.py).",
        ), cfg.reports_dir)

    if verdict != "PASS" and not args.no_halt:
        print("\n!!! SMILES QC GATE FAILED — RQ5 modeling halted. !!!")
        return 2
    print("\nSMILES QC gate PASSED (or --no-halt). Proceed to RQ5 dataset build.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
