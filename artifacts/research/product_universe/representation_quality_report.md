# Representation-Quality Report — Phase 2 (Product Universe)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 9133051
> · script `scripts/phase2_product_universe.py` · computed from committed data.

## Product types — every product kept (1,916 drugs; non-graph NOT deleted)

| product_type | #drugs | #with valid graph |
|---|---:|---:|
| biologic_or_macromolecule | 99 | 0 |
| fixed_dose_combination | 62 | 0 |
| inorganic_or_electrolyte | 58 | 0 |
| small_molecule_graph_valid | 1,499 | 1,499 |
| unresolved_small_molecule | 178 | 0 |
| vaccine | 20 | 0 |

- **1,499** drugs have a valid molecular graph; **417** do not and are
  RETAINED in the main universe via non-structural modalities (id / name / category).
- `non_graph_scientifically_expected` = 239
  (biologics, vaccines, electrolytes, fixed-dose combinations — a graph is not scientifically
  meaningful; **no fake graphs are fabricated**).
- `unresolved_mapping_gap` = 178 (small molecules that COULD
  have a graph but RxNorm->SMILES mapping failed — an improvable gap, not a deletion).
- `graph_absence_explicitly_flagged` = 417: for every
  non-graph drug the missing graph is recorded as a modality flag (absence as INFORMATION).

> **Baseline view.** `has_ingredient_resolution` / `has_component_graphs` are set False here (the
> as-modeled frozen-GINE representation). The committed Stage-4 recovery (5/178 unmapped -> real
> graphs; 27/62 combinations -> component graphs) refines them; merging Stage-4 is a Phase-5
> (Representation squad) job, not a Phase-2 reconciliation.

## Pair-type flags (non-exclusive; over 211,989 modeled pairs)

| pair_type | #pairs | % |
|---|---:|---:|
| `small_molecule_x_small_molecule` | 157,889 | 74.5% |
| `small_molecule_x_biologic` | 15,928 | 7.5% |
| `small_molecule_x_vaccine` | 358 | 0.2% |
| `small_molecule_x_electrolyte` | 8,722 | 4.1% |
| `biologic_containing_pair` | 18,041 | 8.5% |
| `vaccine_containing_pair` | 405 | 0.2% |
| `electrolyte_containing_pair` | 10,207 | 4.8% |
| `fdc_containing_pair` | 6,458 | 3.0% |
| `non_graph_containing_pair` | 54,100 | 25.5% |
| `unresolved_containing_pair` | 21,887 | 10.3% |

`non_graph_containing_pair` = 54,100 pairs are KEPT by the no-drop
universe and DELETED only by the graph-only ablation (which is therefore a narrow molecular
ablation, never the main clinical system).

## Acceptance criteria
- [x] every product has exactly one primary product_type (1,916 rows, sum of types == 1,916)
- [x] every product has representation-quality fields
- [x] non-graph products remain in the main universe (417 retained)
- [x] graph-only filtering is labeled ablation-only (see pair-type table + denominator report)
- [x] no fake graphs for non-small-molecules (has_valid_graph False for all biologics/vaccines/
      electrolytes/combinations)
