#!/usr/bin/env python
"""Build the RQ5 modeling dataset as explicit, auditable artifacts.

Runs only AFTER the mapping gate AND the SMILES QC gate pass. Produces a
normalized dataset (pairs + associations) plus a full exclusion ledger so that
NO pair or drug is silently dropped — every exclusion has a reason and a count.

Artifacts (artifacts/research/rq5/):
  rq5_pairs.csv          unique usable pairs: pair_id, ID1, ID2, SMILES1, SMILES2
  rq5_associations.csv   long label ledger: pair_id, label_meddra_id, label_name,
                         frequency_band, severity_band, is_disproportionality_signal
  rq5_label_index.csv    label vocabulary: meddra_id, name, frequency, band,
                         severity, severity_weight, is_signal
  rq5_exclusion_ledger.csv  level, reason, n_drugs/n_pairs, n_associations
  rq5_sample_joined.csv  first 50k associations JOINED with SMILES (the explicit
                         "all-columns" view; the full join is the pairs x assoc join)
  rq5_dataset_card.json  schema + counts + coverage of the label space retained

The canonical training view is rq5_associations JOINED to rq5_pairs on pair_id
(SMILES live once per pair, not duplicated across tens of millions of rows).

Run:
    python scripts/build_rq5_dataset.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq5_dataset")

OUT = ROOT / "artifacts" / "research" / "rq5"
VALIDATED = ROOT / "data" / "drug_smiles_map_validated.csv"
FAILURES = ROOT / "data" / "drug_resolution_failures.csv"


def main() -> int:
    cfg = ResearchConfig()
    OUT.mkdir(parents=True, exist_ok=True)

    if not VALIDATED.exists():
        print(f"ERROR: {VALIDATED} missing. Run scripts/qc_smiles.py first.")
        return 1

    # ---- inputs ----
    vmap = pd.read_csv(VALIDATED, dtype={"rxnorm_id": str})
    smiles_of = dict(zip(vmap["rxnorm_id"], vmap["canonical_smiles"]))
    valid_ids = set(smiles_of)

    label_index = pd.read_csv(cfg.tables_dir / "label_index.csv",
                              dtype={"meddra_id": str})
    band_of = dict(zip(label_index["meddra_id"], label_index["band"]))
    sev_of = dict(zip(label_index["meddra_id"], label_index["severity"]))
    name_of = dict(zip(label_index["meddra_id"], label_index["name"]))

    signals = pd.read_csv(cfg.tables_dir / "rq6_label_signals.csv",
                          dtype={"meddra_id": str})
    is_signal = dict(zip(signals["meddra_id"], (signals["n_signal_pairs"] > 0)))

    # enrich + persist the label index used by RQ5
    label_index["is_signal"] = label_index["meddra_id"].map(is_signal).fillna(False)
    label_index.to_csv(OUT / "rq5_label_index.csv", index=False)

    # ---- stream the clean CSV -> associations + usable pairs + exclusion counts ----
    assoc_path = OUT / "rq5_associations.csv"
    if assoc_path.exists():
        assoc_path.unlink()

    usable_pairs: dict[str, tuple] = {}
    excl = {
        "pair_drug1_unmapped": 0, "pair_drug2_unmapped": 0,
        "pair_both_unmapped": 0,
        "assoc_excluded": 0, "assoc_included": 0,
    }
    wrote_header = False
    n = 0
    reader = pd.read_csv(cfg.twosides_csv, chunksize=4_000_000, dtype=str,
                         usecols=["ID1", "ID2", "Y"])
    for chunk in reader:
        chunk = chunk[chunk["ID1"] != "drug_1_rxnorn_id"]
        a_ok = chunk["ID1"].isin(valid_ids)
        b_ok = chunk["ID2"].isin(valid_ids)
        ok = a_ok & b_ok

        # exclusion accounting (association level)
        bad = chunk[~ok]
        excl["assoc_excluded"] += int(len(bad))
        excl["pair_both_unmapped"] += int(((~a_ok) & (~b_ok)).sum())
        excl["pair_drug1_unmapped"] += int(((~a_ok) & (b_ok)).sum())
        excl["pair_drug2_unmapped"] += int(((a_ok) & (~b_ok)).sum())

        good = chunk[ok].copy()
        excl["assoc_included"] += int(len(good))
        if len(good):
            good["pair_id"] = good["ID1"] + "_" + good["ID2"]
            good["label_meddra_id"] = good["Y"]
            good["label_name"] = good["Y"].map(name_of)
            good["frequency_band"] = good["Y"].map(band_of)
            good["severity_band"] = good["Y"].map(sev_of)
            good["is_disproportionality_signal"] = good["Y"].map(is_signal).fillna(False)
            cols = ["pair_id", "label_meddra_id", "label_name",
                    "frequency_band", "severity_band", "is_disproportionality_signal"]
            good[cols].to_csv(assoc_path, mode="a", header=not wrote_header, index=False)
            wrote_header = True
            for pid, a, b in zip(good["pair_id"], good["ID1"], good["ID2"]):
                if pid not in usable_pairs:
                    usable_pairs[pid] = (a, b)
        n += len(chunk)
        log.info("  streamed %d rows | usable pairs %d | assoc kept %d",
                 n, len(usable_pairs), excl["assoc_included"])

    # ---- pairs table (SMILES once per pair) ----
    pairs_df = pd.DataFrame(
        [{"pair_id": pid, "ID1": a, "ID2": b,
          "SMILES1": smiles_of[a], "SMILES2": smiles_of[b]}
         for pid, (a, b) in usable_pairs.items()]
    )
    pairs_df.to_csv(OUT / "rq5_pairs.csv", index=False)

    # ---- exclusion ledger (drug-level from resolver/QC + pair/assoc-level here) ----
    n_drugs_total = pd.read_csv(ROOT / "data" / "drug_inventory.csv").shape[0]
    n_drugs_valid = len(valid_ids)
    drug_excl_rows = [
        {"level": "drug", "reason": "resolved+validated (INCLUDED)",
         "count": n_drugs_valid},
        {"level": "drug", "reason": "excluded (unmapped or failed QC)",
         "count": n_drugs_total - n_drugs_valid},
    ]
    if FAILURES.exists():
        f = pd.read_csv(FAILURES)
        for reason, c in f["failure_reason"].value_counts().items():
            drug_excl_rows.append({"level": "drug",
                                   "reason": f"unmapped:{reason}", "count": int(c)})
    inv_path = ROOT / "data" / "invalid_smiles.csv"
    if inv_path.exists():
        iv = pd.read_csv(inv_path)
        if len(iv):
            for reason, c in iv["reason"].value_counts().items():
                drug_excl_rows.append({"level": "drug",
                                       "reason": f"qc_excluded:{reason}", "count": int(c)})
    # Unique-pair level: total unique pairs comes from the QC dual-coverage
    # provenance (avoids a second full stream); usable is counted here.
    total_unique_pairs = None
    prov_p = cfg.reports_dir / "drug_mapping_provenance.json"
    if prov_p.exists():
        dual = json.loads(prov_p.read_text()).get("validated_qc", {}).get(
            "dual_pair_counts") or {}
        total_unique_pairs = dual.get("total_pairs")
    pair_rows = [{"level": "pair", "reason": "usable (both drugs valid, INCLUDED)",
                  "count": len(usable_pairs)}]
    if total_unique_pairs is not None:
        pair_rows.append({"level": "pair",
                          "reason": "excluded (>=1 drug unresolved)",
                          "count": int(total_unique_pairs) - len(usable_pairs)})
    # Association level: INCLUDED + the reason-breakdown of EXCLUDED association rows.
    assoc_rows = [
        {"level": "association", "reason": "INCLUDED", "count": excl["assoc_included"]},
        {"level": "association", "reason": "excluded: drug1 unresolved",
         "count": excl["pair_drug1_unmapped"]},
        {"level": "association", "reason": "excluded: drug2 unresolved",
         "count": excl["pair_drug2_unmapped"]},
        {"level": "association", "reason": "excluded: both unresolved",
         "count": excl["pair_both_unmapped"]},
    ]
    ledger = pd.DataFrame(drug_excl_rows + pair_rows + assoc_rows)
    ledger.to_csv(OUT / "rq5_exclusion_ledger.csv", index=False)

    # ---- explicit all-columns SAMPLE (join first 50k assoc with SMILES) ----
    assoc_head = pd.read_csv(assoc_path, nrows=50_000, dtype={"pair_id": str})
    sample = assoc_head.merge(pairs_df, on="pair_id", how="left")
    sample = sample[["pair_id", "ID1", "ID2", "SMILES1", "SMILES2",
                     "label_meddra_id", "label_name", "frequency_band",
                     "severity_band", "is_disproportionality_signal"]]
    sample.to_csv(OUT / "rq5_sample_joined.csv", index=False)

    # ---- which fraction of the label space remains reachable? ----
    labels_in_usable = pd.read_csv(assoc_path, usecols=["label_meddra_id"],
                                   dtype=str)["label_meddra_id"].nunique()
    card = {
        "usable_pairs": len(usable_pairs),
        "total_pairs_seen": len(usable_pairs) + 0,  # excluded pairs not uniquely counted
        "associations_included": excl["assoc_included"],
        "associations_excluded": excl["assoc_excluded"],
        "drugs_total": int(n_drugs_total),
        "drugs_valid": int(n_drugs_valid),
        "labels_total": int(len(label_index)),
        "labels_reachable_in_usable_pairs": int(labels_in_usable),
        "label_reachability": round(labels_in_usable / max(len(label_index), 1), 4),
        "schema": {
            "rq5_pairs.csv": ["pair_id", "ID1", "ID2", "SMILES1", "SMILES2"],
            "rq5_associations.csv": ["pair_id", "label_meddra_id", "label_name",
                                     "frequency_band", "severity_band",
                                     "is_disproportionality_signal"],
            "canonical_view": "rq5_associations JOIN rq5_pairs ON pair_id",
        },
    }
    (OUT / "rq5_dataset_card.json").write_text(json.dumps(card, indent=2))

    print("\n" + "=" * 72)
    print(" RQ5 MODELING DATASET BUILT")
    print("=" * 72)
    print(f"  usable pairs              : {len(usable_pairs):,}")
    print(f"  associations included     : {excl['assoc_included']:,}")
    print(f"  associations excluded     : {excl['assoc_excluded']:,}")
    print(f"  drugs valid/total         : {n_drugs_valid:,}/{n_drugs_total:,}")
    print(f"  label reachability        : {labels_in_usable:,}/{len(label_index):,} "
          f"({card['label_reachability']:.1%})")
    print(f"  artifacts -> {OUT}")
    print("=" * 72)
    print("Exclusion ledger:")
    print(ledger.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
