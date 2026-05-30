#!/usr/bin/env python
"""RxNorm -> SMILES resolution gate (RQ5 precondition).

Auditable mapping pipeline — nothing is silently dropped:
  1. list unique drugs from TWOSIDES (inventory, with usage counts)
  2. map name -> SMILES via PubChem PUG-REST (cached, resumable);
     optional DrugBank offline accelerator if a name+smiles file is provided
  3. persist mapping tables (drug_smiles_map.csv, drug_resolution_failures.csv)
  4. report coverage (per-drug, usage-weighted, and per-PAIR)
  5. categorize every failure with a reason
  6. GATE: stop (non-zero exit) if coverage is insufficient for modeling
  7. write a mapping-provenance report

Run:
    python scripts/resolve_drug_structures.py                    # full
    python scripts/resolve_drug_structures.py --max-lookups 500  # incremental PubChem
    python scripts/resolve_drug_structures.py --pair-coverage    # also stream pair cov
    python scripts/resolve_drug_structures.py --no-halt          # measure, don't raise
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research import drug_resolver as DR  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("resolve")

RAW_XZ = ROOT / "data" / "raw" / "TWOSIDES.csv.xz"
INVENTORY = ROOT / "data" / "drug_inventory.csv"
SMILES_MAP = ROOT / "data" / "drug_smiles_map.csv"
FAILURES = ROOT / "data" / "drug_resolution_failures.csv"
PUBCHEM_CACHE = ROOT / "data" / "pubchem_name_smiles_cache.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-lookups", type=int, default=None,
                   help="cap PubChem lookups this run (resumable via cache)")
    p.add_argument("--pair-coverage", action="store_true",
                   help="also stream the clean CSV to compute per-pair coverage")
    p.add_argument("--no-halt", action="store_true")
    p.add_argument("--sleep", type=float, default=0.2)
    args = p.parse_args()

    cfg = ResearchConfig()
    cfg.ensure_dirs()
    gate_cfg = DR.MappingGateConfig()

    # 1. inventory
    inv = DR.extract_drug_inventory(RAW_XZ, INVENTORY)
    print(f"[1] unique drugs: {len(inv):,}  "
          f"(top usage: {inv.iloc[0]['name']} = {int(inv.iloc[0]['n_pair_rows']):,} rows)")

    # 2a. (optional) DrugBank offline accelerator
    mapped = inv.assign(smiles=None, source=None)
    db_file = ROOT / "data" / "drugbank_name_smiles.csv"
    if db_file.exists():
        import pandas as pd
        db = pd.read_csv(db_file)
        idx = DR.build_drugbank_name_index(db)
        mapped = DR.map_via_drugbank(inv, idx)
        log.info("DrugBank offline mapped %d", int(mapped['smiles'].notna().sum()))

    # 2b. PubChem for the remainder
    need = mapped[mapped["smiles"].isna()]["name"].dropna().unique().tolist()
    pub = DR.map_via_pubchem(need, PUBCHEM_CACHE, sleep=args.sleep,
                             max_lookups=args.max_lookups)
    mapped = DR.apply_pubchem(mapped, pub)
    print(f"[2] mapped {int(mapped['smiles'].notna().sum()):,} / {len(mapped):,} drugs")

    # 3. persist mapping tables
    mapped_out = mapped[mapped["smiles"].notna()][
        ["rxnorm_id", "name", "n_pair_rows", "smiles", "source"]]
    mapped_out.to_csv(SMILES_MAP, index=False)
    failures = DR.categorize_failures(mapped)
    failures.to_csv(FAILURES, index=False)
    print(f"[3] persisted: {SMILES_MAP.name} ({len(mapped_out):,}), "
          f"{FAILURES.name} ({len(failures):,})")

    # 4/5. coverage + failure categories
    pair_counts = None
    if args.pair_coverage:
        mapped_ids = set(mapped_out["rxnorm_id"].astype(str))
        log.info("streaming clean CSV for per-pair coverage ...")
        pair_counts = DR.compute_pair_coverage(cfg.twosides_csv, mapped_ids)
    rep = DR.coverage_report(mapped, failures, gate_cfg, pair_counts=pair_counts)

    print("\n" + "=" * 70)
    print(" DRUG STRUCTURE RESOLUTION — COVERAGE")
    print("=" * 70)
    print(f"  drugs mapped            : {rep.n_drugs_mapped:,}/{rep.n_drugs:,} "
          f"({rep.drug_coverage:.1%})")
    print(f"  usage-weighted coverage : {rep.pairweighted_drug_coverage:.1%}")
    if rep.pair_coverage is not None:
        print(f"  PAIR coverage (both)    : {rep.n_pairs_usable:,}/"
              f"{rep.n_pairs_total:,} ({rep.pair_coverage:.1%})")
    print(f"  sources                 : {rep.source_counts}")
    print(f"  failure categories      : {rep.failure_counts}")
    print(f"  GATE checks             : {rep.gate}")
    print(f"  VERDICT                 : {rep.verdict}")
    print("=" * 70)

    # 7. provenance
    prov = {
        "inventory": str(INVENTORY), "smiles_map": str(SMILES_MAP),
        "failures": str(FAILURES), "pubchem_cache": str(PUBCHEM_CACHE),
        "gate_config": asdict(gate_cfg),
        "coverage": asdict(rep),
    }
    (cfg.reports_dir / "drug_mapping_provenance.json").write_text(
        json.dumps(prov, indent=2, default=str))

    # RQ-adjacent answer (the mapping gate is part of the auditable record)
    if rep.verdict == "PASS" or args.no_halt:
        save_answer(new_answer(
            "RQ5",
            experiment="scripts/resolve_drug_structures.py -> RxNorm->SMILES gate "
                       "(inventory + PubChem/DrugBank mapping + coverage)",
            metrics=["drug_coverage", "pairweighted_drug_coverage", "pair_coverage"],
            key_results={
                "drugs_mapped": rep.n_drugs_mapped, "n_drugs": rep.n_drugs,
                "drug_coverage": round(rep.drug_coverage, 4),
                "pairweighted_drug_coverage": round(rep.pairweighted_drug_coverage, 4),
                "pair_coverage": (round(rep.pair_coverage, 4)
                                  if rep.pair_coverage is not None else None),
                "mapping_gate_verdict": rep.verdict,
            },
            evidence_artifacts=[str(SMILES_MAP), str(FAILURES),
                                str(cfg.reports_dir / "drug_mapping_provenance.json")],
            answer=("Drug-structure resolution status for RQ5 modeling: coverage "
                    f"{rep.drug_coverage:.1%} of drugs / "
                    f"{rep.pairweighted_drug_coverage:.1%} usage-weighted"
                    + (f" / {rep.pair_coverage:.1%} of pairs"
                       if rep.pair_coverage is not None else "")
                    + f". Mapping gate: {rep.verdict}. Unmapped drugs are retained "
                    "with failure categories (no silent drops)."),
            limitations="PubChem name resolution misses biologics/mixtures by "
                        "design; those drugs cannot be graph-encoded and are "
                        "explicitly excluded with a reason, not hidden.",
            next_step=("Train the frequency-stratified long-tail heads on the "
                       "pair-covered subset; report what fraction of the label "
                       "space remains reachable after structure filtering."),
        ), cfg.reports_dir)

    if rep.verdict != "PASS" and not args.no_halt:
        print("\n!!! MAPPING GATE FAILED — RQ5 modeling halted. !!!")
        print("Raise coverage (more PubChem lookups / a DrugBank name-smiles file) "
              "or relax MappingGateConfig with justification, then re-run.")
        return 2
    print("\nMapping gate PASSED (or --no-halt). RQ5 modeling may proceed on the "
          "pair-covered subset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
