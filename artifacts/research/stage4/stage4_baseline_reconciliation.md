# Stage 4 — Baseline Representation Reconciliation Audit

Reconciles the 417 non-graph drugs against the 295 failure-file drugs. The 417 are NOT all mapping failures; recovery must start from reconciled baseline states, not the raw count.

**Inventory:** 1916 drugs — 1499 already-graph-usable, 417 non-graph.

**Non-graph reconciliation:** 178 true mapping failures (no SMILES, in failures file) + 239 deliberately graph-excluded by scientific class (58 inorganic/electrolyte with ion SMILES, 62 combination/product-level, 119 biologic/peptide/vaccine).

## Table 1 — Baseline states (drug / pair / association footprint)

| baseline_state | n_drugs | n_pairs_touched | n_associations_touched | examples |
|---|---|---|---|---|
| already_graph_usable | 1499 | 207920 | 42396964 | Aspirin, Acetaminophen, Furosemide, Omeprazole |
| true_mapping_failure | 178 | 21887 | 2854563 | Vitamin D, Enoxaparin, POLYETHYLENE GLYCOL 3350, Etanercept |
| resolved_but_graph_excluded | 58 | 10207 | 2208059 | Potassium Chloride, Calcium, Potassium, Magnesium Oxide |
| component_or_product_level_concept | 62 | 6458 | 752979 | Insulin Lispro, Insulin, Aspart, Human, Vitamin B Complex, Calcium Gluconate |
| biologic_or_peptide_or_vaccine | 119 | 18428 | 2806605 | Insulin Glargine, adalimumab, heparin, rituximab |

## Table 2 — Encodability class x failures-file membership

| encodability_class | in_failures_file | not_in_failures_file | total |
|---|---|---|---|
| encodable_unmapped | 178 | 0 | 178 |
| resolved | 0 | 1499 | 1499 |
| unencodable | 117 | 122 | 239 |

## Table 3 — Per-category recoverability analysis

| current_category | scientifically_recoverable | recovery_route | should_become_graph | notes |
|---|---|---|---|---|
| already_graph_usable (small_molecule) | N/A (already usable) | none | already a graph | excluded from recovery; 1499 validated molecular graphs. |
| true_mapping_failure (unmapped small molecule) | YES (likely name-mapping gap) | RxNav ingredient/precise-ingredient -> PubChem/UniChem/ChEMBL/DrugCentral SMILES -> RDKit validate | YES (ordinary small molecules) | highest-value lane: these are drug-like molecules we failed to map by name; improvable. |
| resolved_but_graph_excluded (inorganic/electrolyte) | PARTIALLY (chemically representable, weak as a drug-like graph) | 3-way compare: (a) ion/formula graph, (b) electrolyte category embedding, (c) current id/name/category fallback | NOT as an ordinary drug-like molecule | a single Na+/Cl-/K+ ion graph carries little structural signal; do NOT treat as ordinary molecules; decide by comparison, do not bake in. |
| component_or_product_level_concept (combination) | YES (decomposable to ingredients) | RxNav SCD/SBD -> ingredient RxCUIs / DailyMed SPL -> per-ingredient SMILES -> COMPONENT graphs (a set, never one fused fake graph) | PARTLY (multiset of ingredient graphs, not a single graph) | represent as a bag of ingredient graphs + combination flag; preserves no-drop. |
| biologic_or_peptide_or_vaccine | PARTIALLY (non-graph representation) | recover sequence (UniProt/peptide) / biologic category / mechanism-target; else biologic category + id/name embedding | NO (do not force fake small-molecule graphs) | vaccines especially -> antigen/category representation only; 119 drugs (99 biologic + 20 vaccine). |

## Key finding

- **Do not treat all 417 as mapping failures.** Only **178** (`true_mapping_failure`) are improvable name-mapping gaps that should become single graphs.
- **58** inorganic/electrolytes have ion SMILES but are graph-excluded by a scientific decision — evaluate via a 3-way comparison, do not force drug-like graphs.
- **62** combinations are product-level concepts — decompose to component graphs, never one fused fake graph.
- **119** biologics/peptides/vaccines route to sequence/category/target representations — never fake small-molecule graphs.
- The Stage-4 recovery pipeline starts from these reconciled states.
