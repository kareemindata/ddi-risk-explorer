# Molecular Feature Inventory (Phase 5.5M-C)

> Provenance 2026-06-28 · scripts/phase5_5m_molecular_features.py · RDKit + canonical SMILES.

## Availability (searched the repo)
| feature | status | scope |
|---|---|---|
| canonical SMILES | **available** (`data/drug_smiles_map_validated.csv`) | graph-valid small molecules |
| RDKit | **available** (installed) | — |
| frozen GINE graph embeddings | **available** (`rq5_drug_graph_emb.npz`, 128-d) | small molecules; already an ASL input |
| Morgan / ECFP4 | **computed** (1024-bit) | 1,499 small molecules |
| MACCS keys | **computed** (167-bit) | 1,499 |
| atom/bond-type counts | **computed** (single/double/triple/aromatic) | 1,499 |
| descriptors (MW, TPSA, logP, HBD/HBA, rotatable, rings, aromatic rings, heteroatoms, FractionCSP3, formal charge) | **computed** | 1,499 |
| functional-group SMARTS flags (20: carboxylic acid, amide, amine, hydroxyl, halogen, nitro, sulfonamide, michael acceptor, epoxide, …) | **computed** | 1,499 |
| FDC decomposition into ingredient graphs | **not computed** (Stage-4 partial recovery exists; deferred) | fixed-dose combinations |
| external descriptors (e.g. predicted CYP/target affinity) | **not available** (would need external public source) | — |

## Coverage (`molecular_coverage_report.csv`)
- **1,499 / 1,916** drugs featurized (all graph-valid small molecules; **0 SMILES parse failures**).
- **417 non-graph products get NO molecular features** (biologic 99, unresolved 178, FDC 62, inorganic
  58, vaccine 20) — **no fake graphs**. They remain in the full clinical universe via non-structural
  modalities; molecular/bond-aware claims apply ONLY to the small-molecule subset.

## What is missing and why
- FDC ingredient graphs (multi-component; Stage-4 recovered 27/62 — not wired here).
- Mechanistic/target features (CYP metabolism, transporter, receptor affinity) — need external curated
  sources; out of scope for this phase (would be a separate data-acquisition effort).
