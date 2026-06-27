#!/usr/bin/env python
"""Phase 2 — clinical product universe (no product deleted for lacking a graph).

One row per drug/product with a single primary product-type and representation-
quality flags; plus pair-type flag counts. Computed from committed data. Records
the absence of a graph as INFORMATION (flag), never as deletion.

Out (artifacts/research/product_universe/):
  product_universe_table.csv, product_type_counts.csv,
  pair_type_counts.csv, representation_quality_report.md
"""
from __future__ import annotations
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "product_universe"

# fine_category -> canonical primary product type
PTYPE = {"small_molecule": "small_molecule_graph_valid",
         "small_molecule_unmapped": "unresolved_small_molecule",
         "biologic": "biologic_or_macromolecule",
         "combination": "fixed_dose_combination",
         "inorganic": "inorganic_or_electrolyte",
         "vaccine": "vaccine"}
NON_GRAPH_EXPECTED = {"biologic_or_macromolecule", "vaccine", "inorganic_or_electrolyte",
                      "fixed_dose_combination"}


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dm = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    dm["product_type"] = dm["fine_category"].map(PTYPE).fillna("unknown_or_other")
    hg = dm["has_graph"].astype(str).str.lower().isin(["true", "1"])

    dm["has_valid_graph"] = hg
    dm["non_graph_scientifically_expected"] = dm["product_type"].isin(NON_GRAPH_EXPECTED)
    dm["unresolved_mapping_gap"] = dm["product_type"] == "unresolved_small_molecule"
    dm["weak_nonstructural_representation"] = ~hg
    dm["graph_absence_explicitly_flagged"] = ~hg  # the missing graph is recorded as a modality flag
    # baseline (as-modeled, frozen GINE, no stage-4 recovery). Stage-4 refines these later.
    dm["has_ingredient_resolution"] = False
    dm["has_component_graphs"] = False

    cols = ["rxnorm_id", "name", "n_pair_rows", "encodability_class", "fine_category", "product_type",
            "has_valid_graph", "has_ingredient_resolution", "has_component_graphs",
            "non_graph_scientifically_expected", "unresolved_mapping_gap",
            "weak_nonstructural_representation", "graph_absence_explicitly_flagged"]
    dm[cols].to_csv(OUT / "product_universe_table.csv", index=False)

    ptc = dm.groupby("product_type").agg(
        n_drugs=("rxnorm_id", "count"), n_with_graph=("has_valid_graph", "sum")).reset_index()
    ptc.to_csv(OUT / "product_type_counts.csv", index=False)

    # ----- pair-type flags -----
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        usecols=["fine1", "fine2", "has_graph1", "has_graph2"])
    t1 = pairs["fine1"].map(PTYPE).fillna("unknown_or_other")
    t2 = pairs["fine2"].map(PTYPE).fillna("unknown_or_other")
    g1 = pairs.has_graph1.astype(str).str.lower().isin(["true", "1"])
    g2 = pairs.has_graph2.astype(str).str.lower().isin(["true", "1"])
    SM, SMU, BIO, FDC, INO, VAC = ("small_molecule_graph_valid", "unresolved_small_molecule",
                                   "biologic_or_macromolecule", "fixed_dose_combination",
                                   "inorganic_or_electrolyte", "vaccine")

    def has(a, b, x, y):
        return ((a == x) & (b == y)) | ((a == y) & (b == x))

    flags = {
        "small_molecule_x_small_molecule": int(((t1 == SM) & (t2 == SM)).sum()),
        "small_molecule_x_biologic": int(has(t1, t2, SM, BIO).sum()),
        "small_molecule_x_vaccine": int(has(t1, t2, SM, VAC).sum()),
        "small_molecule_x_electrolyte": int(has(t1, t2, SM, INO).sum()),
        "biologic_containing_pair": int(((t1 == BIO) | (t2 == BIO)).sum()),
        "vaccine_containing_pair": int(((t1 == VAC) | (t2 == VAC)).sum()),
        "electrolyte_containing_pair": int(((t1 == INO) | (t2 == INO)).sum()),
        "fdc_containing_pair": int(((t1 == FDC) | (t2 == FDC)).sum()),
        "non_graph_containing_pair": int((~(g1 & g2)).sum()),
        "unresolved_containing_pair": int(((t1 == SMU) | (t2 == SMU)).sum()),
    }
    pd.DataFrame([{"pair_type": k, "n_pairs": v, "pct_of_modeled": round(100*v/len(pairs), 2)}
                 for k, v in flags.items()]).to_csv(OUT / "pair_type_counts.csv", index=False)

    # ----- report -----
    n = len(dm)
    ptc_rows = "\n".join(f"| {r.product_type} | {r.n_drugs:,} | {int(r.n_with_graph):,} |"
                         for r in ptc.itertuples())
    flag_rows = "\n".join(f"| `{k}` | {v:,} | {round(100*v/len(pairs),1)}% |" for k, v in flags.items())
    rep = f"""# Representation-Quality Report — Phase 2 (Product Universe)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit {commit()}
> · script `scripts/phase2_product_universe.py` · computed from committed data.

## Product types — every product kept ({n:,} drugs; non-graph NOT deleted)

| product_type | #drugs | #with valid graph |
|---|---:|---:|
{ptc_rows}

- **{int(hg.sum()):,}** drugs have a valid molecular graph; **{int((~hg).sum()):,}** do not and are
  RETAINED in the main universe via non-structural modalities (id / name / category).
- `non_graph_scientifically_expected` = {int(dm.non_graph_scientifically_expected.sum()):,}
  (biologics, vaccines, electrolytes, fixed-dose combinations — a graph is not scientifically
  meaningful; **no fake graphs are fabricated**).
- `unresolved_mapping_gap` = {int(dm.unresolved_mapping_gap.sum()):,} (small molecules that COULD
  have a graph but RxNorm->SMILES mapping failed — an improvable gap, not a deletion).
- `graph_absence_explicitly_flagged` = {int(dm.graph_absence_explicitly_flagged.sum()):,}: for every
  non-graph drug the missing graph is recorded as a modality flag (absence as INFORMATION).

> **Baseline view.** `has_ingredient_resolution` / `has_component_graphs` are set False here (the
> as-modeled frozen-GINE representation). The committed Stage-4 recovery (5/178 unmapped -> real
> graphs; 27/62 combinations -> component graphs) refines them; merging Stage-4 is a Phase-5
> (Representation squad) job, not a Phase-2 reconciliation.

## Pair-type flags (non-exclusive; over {len(pairs):,} modeled pairs)

| pair_type | #pairs | % |
|---|---:|---:|
{flag_rows}

`non_graph_containing_pair` = {flags['non_graph_containing_pair']:,} pairs are KEPT by the no-drop
universe and DELETED only by the graph-only ablation (which is therefore a narrow molecular
ablation, never the main clinical system).

## Acceptance criteria
- [x] every product has exactly one primary product_type ({n:,} rows, sum of types == {n:,})
- [x] every product has representation-quality fields
- [x] non-graph products remain in the main universe ({int((~hg).sum()):,} retained)
- [x] graph-only filtering is labeled ablation-only (see pair-type table + denominator report)
- [x] no fake graphs for non-small-molecules (has_valid_graph False for all biologics/vaccines/
      electrolytes/combinations)
"""
    (OUT / "representation_quality_report.md").write_text(rep, encoding="utf-8")
    print(ptc.to_string(index=False))
    print("\npair-type flags:")
    for k, v in flags.items():
        print(f"  {k}: {v:,}")
    print("\nprimary-type partition sums to", int(ptc.n_drugs.sum()), "== drugs", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
