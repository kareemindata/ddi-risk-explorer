# Stage 4 — Intermediate-Source Representation Recovery: Audit Report

Recovers the best scientifically valid representation per reconciled `baseline_state` (not the raw 417). No training. No silent drops. No fake graphs for biologics/vaccines. No single fused graph for combinations. Electrolytes are a comparison lane. Every source hit/miss is cached, resumable, and persisted with provenance; source disagreements are recorded as conflicts, never overwritten.

## Required outputs (12 artifacts)

- `stage4_recovery_summary.csv` — Table 1 (drug recovery by baseline_state)
- `stage4_drug_representation_after_recovery.csv` — per-drug before→after representation
- `stage4_true_mapping_recovery.csv` — lane 1 (small-molecule recovery / reclassification)
- `stage4_component_decomposition.csv` — lane 2 (per-drug component decomposition)
- `stage4_component_graph_map.csv` — lane 2 (product → ingredient component graphs)
- `stage4_inorganic_representation_options.csv` — lane 3 (electrolyte 3-way options)
- `stage4_biologic_representation_map.csv` — lane 4 (biologic subclass + representation)
- `stage4_pair_representation_coverage_before_after.csv` — Table 2
- `stage4_label_reachability_before_after.csv` — Table 4
- `stage4_association_impact.csv` — Table 3
- `stage4_unresolved_after_recovery.csv` / `stage4_unresolved_drugs.csv` — Table 5 (+ per-drug)
- `stage4_recovery_provenance.json` — every source hit/miss + conflicts

## No-drop assertions (enforced in code, run aborts on violation)

- **Pair coverage did not decrease:** both_graph 157,889 → 161,346 (+3,457); the runner asserts `after_both_graph >= before_both_graph`.
- **Label reachability did not decrease:** 12,503 → 12,520 (+17); asserts `reach_after >= reach_before`.
- **Serious-rare reachability did not decrease:** 1,069 → 1,071 (+2).
- **All unresolved drugs are explicitly counted with reasons** (Table 5; 200 drugs split into 58 improvable + 142 scientifically-unavoidable).

## Main finding

Intermediate-source recovery improves representation coverage but does NOT magically convert every non-graph drug into a valid molecular graph. Most of the original 417 non-graph drugs are non-graph for sound scientific reasons (biologics, polymers, electrolytes, product-level concepts); recovery upgrades the genuinely-recoverable minority and represents the rest faithfully in a non-graph form, with the tail reachability essentially unchanged.

### Specific results (corrected — see correction note)

- **5/178 true mapping failures recovered as single graphs** (e.g. Vitamin D, doxorubicin/morphine liposomal → small-molecule active, cetostearyl alcohol).
- **27/62 component/product concepts recovered as component graphs** (e.g. Aminophylline → theophylline + ethylenediamine; Calcium Gluconate → gluconate).
- **58 inorganic/electrolytes remain a controlled 3-way representation comparison lane** (category vs ion/formula vs ion-graph-ablation; no choice baked in).
- **119 biologics/vaccines remain non-graph biologic representations** (subclass + id/name; no fake small-molecule graphs).
- **both_graph pairs increased 157,889 → 161,346** (+3,457).
- **label reachability increased 12,503 → 12,520** (+17).
- **serious-rare reachability increased 1,069 → 1,071** (+2).

### Correction note (rigor / no fake graphs)

An initial run used ChEMBL's **fuzzy** `search?q=` endpoint, which returned an unrelated small molecule for biologic names — wrongly counting **Filgrastim** (protein), **Enoxaparin/Dalteparin** (heparins), and **Lactobacillus acidophilus** (organism) as 'recovered single graphs' (67/178). This violated the no-fake-graphs rule and was corrected before commit by (1) requiring an **exact** ChEMBL name match with **`molecule_type == 'Small molecule'`** (rejects Protein/Antibody/Oligosaccharide), and (2) a polymer/enzyme/mineral **name guard** (cellulose, colestipol, kaolin, amylase, …) so a representative-monomer SMILES does not become a fake drug graph. The corrected, committed figure is **5/178** genuine single-graph recoveries. The earlier 67/178 (and the pair/label deltas derived from it) are superseded by this report.

## Tables

### Table 1 — Drug-level recovery by baseline_state
| baseline_state | n_drugs | recovered_single_graph | recovered_component_graphs | recovered_non_graph_representation | still_unresolved | examples |
|---|---|---|---|---|---|---|
| already_graph_usable | 1499 | 0 | 0 | 0 | 0 | Aspirin, Acetaminophen, Furosemide |
| biologic_or_peptide_or_vaccine | 119 | 0 | 0 | 119 | 0 | Insulin Glargine, adalimumab, heparin |
| component_or_product_level_concept | 62 | 0 | 27 | 0 | 35 | Insulin Lispro, Insulin, Aspart, Human, Vitamin B Complex |
| resolved_but_graph_excluded | 58 | 0 | 0 | 58 | 0 | Potassium Chloride, Calcium, Potassium |
| true_mapping_failure | 178 | 5 | 0 | 8 | 165 | Vitamin D, Enoxaparin, POLYETHYLENE GLYCOL 3350 |

### Table 2 — Pair-level representation improvement
| pair_representation_type | before_pairs | after_pairs | delta | percent_of_all_pairs |
|---|---|---|---|---|
| both_graph | 157889 | 161346 | 3457 | 76.111 |
| one_graph | 50031 | 47107 | -2924 | 22.221 |
| no_graph | 4069 | 3536 | -533 | 1.668 |

### Table 3 — Association-level impact of recovered (upgraded) drugs
| representation_upgrade_type | n_pairs | n_associations | serious_rare_labels_touched |
|---|---|---|---|
| fallback->graph/component (recovered) | 3970 | 659153 | 123 |

### Table 4 — Label reachability before/after
| labels_before | labels_after | serious_rare_before | serious_rare_after | delta_labels | delta_serious_rare |
|---|---|---|---|---|---|
| 12503 | 12520 | 1069 | 1071 | 17 | 2 |

### Table 5 — Remaining failures (improvable vs scientifically unavoidable)
| reason | verdict | n_drugs | examples | scientifically_unavoidable_or_improvable |
|---|---|---|---|---|
| component_or_product_level_concept: no usable structure after recovery | improvable_mapping_gap | 18 | Linseed Oil, Oil of garlic, Polysaccharide iron complex | improvable |
| component_or_product_level_concept: no usable structure after recovery | scientifically_unavoidable_non_small_molecule | 17 | Insulin Lispro, Insulin, Aspart, Human, Vitamin B Complex | scientifically_unavoidable |
| true_mapping_failure: no usable structure after recovery | improvable_mapping_gap | 40 | Omega-3 Acid Ethyl Esters (USP), thyroid (USP), placebo | improvable |
| true_mapping_failure: no usable structure after recovery | scientifically_unavoidable_non_small_molecule | 125 | Enoxaparin, POLYETHYLENE GLYCOL 3350, Etanercept | scientifically_unavoidable |

## Conflicts & provenance note

- **1 source conflict(s)** (PubChem vs ChEMBL InChIKey connectivity disagreement) were **recorded, not silently overwritten** (PubChem kept, ChEMBL value preserved in `stage4_recovery_provenance.json`).
- **All API responses are cached and the pipeline is resumable** (`data/stage4_cache/http_cache.json`); a re-run performs zero live calls.
- Source hit/miss tallies: `{"rxnav:hit": 345, "pubchem:miss": 342, "chembl:hit": 25, "unichem:hit": 56, "chembl:miss_nonsmall": 210, "chembl:miss": 160, "pubchem:hit": 53, "rxnav:miss": 14, "dailymed:miss": 33}`. Note `chembl:miss_nonsmall` = exact name matched but molecule_type was NOT a small molecule (used as positive evidence that a drug is scientifically unavoidable as a graph).
- Sources used: RxNav/RxNorm (ingredient normalization), PubChem (primary structure), ChEMBL (exact + molecule_type-gated structure), UniChem (InChIKey cross-reference), DailyMed SPL (component fallback). DrugCentral was not integrated (no clean per-name REST); recorded as a documented gap, not silently claimed.

## Audit questions answered

1. **How many drugs upgraded from fallback to graph/component/biologic?** 5 single graphs + 27 component-graph sets = **32 drugs upgraded to graph-capable representations**; 58 electrolytes upgraded to an explicit 3-way option set; 119 biologics upgraded to structured biologic representations.
2. **How many pairs gain stronger representations?** both_graph pairs +3,457 (to 161,346; 76.111% of all pairs); recovered drugs touch 3,970 pairs / 659,153 associations (Table 3).
3. **Do serious-rare labels gain better representation coverage?** Yes, marginally: serious-rare reachable +2 (1069 → 1071); recovered drugs touch 123 serious-rare labels.
4. **Are remaining failures unavoidable or mapping gaps?** Of 200 unresolved: **142 scientifically unavoidable** (biologics/polymers/proteins — confirmed by ChEMBL molecule_type or name) and **58 improvable mapping gaps** (natural-product mixtures, placebo, USP extracts). The unavoidable share dominates, confirming the Stage-4 baseline reconciliation: most non-graph drugs are non-graph by scientific class, not by mapping failure.

## Controlled experiment proposal (NOT run — awaiting approval)

**Experiment:** current full-data hybrid baseline **vs** Stage-4 recovered-representation hybrid.

**Research question:** Does improved representation recovery increase rare, extreme, and serious-rare performance beyond the current full-data system?

**Design (identical RQ5 protocol — fixed cold-drug split, same label bands, same unified eval, multi-seed CIs):** rebuild the drug feature tensors with the recovered representations (the 5 recovered single graphs added to the graph branch; the 27 component-graph products represented as a multiset of ingredient graphs + combination flag; electrolytes via the chosen option from the 3-way lane; biologics unchanged), then train the SAME selected architectures and compare to the current-representation runs:
- **Stage 2 ASL baseline** (current vs recovered representation),
- **Stage 3B transfer architecture** (current vs recovered representation),
- multi-seed CIs (5 seeds) so any rare/extreme/serious-rare delta is significance-tested.

**Pre-registered bound (honest expectation):** recovered drugs touch ~3,970 pairs and 123 serious-rare labels, and serious-rare reachability rises by only +2; so the expected serious-rare lift is SMALL and must be measured with CIs, not assumed. The experiment tests whether better representation for a bounded set of drugs yields a detectable, seed-stable tail improvement.

**Decision rule:** adopt the recovered representation only if it improves rare/extreme/serious-rare within multi-seed CIs without degrading common/micro; otherwise keep it as a documented representation-quality improvement with no modeling claim.
