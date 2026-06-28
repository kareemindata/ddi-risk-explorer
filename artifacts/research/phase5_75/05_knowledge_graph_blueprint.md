# Phase 5.75 — Heterogeneous Knowledge-Graph Blueprint + Leakage Classification (Deliverable 5)

> No code. Provenance 2026-06-28. Defines the node/edge schema, what is available now vs external vs
> approximable vs unjustified, and — critically — the **leakage class** of every source.

## Node types
| node | available now | source | notes |
|---|---|---|---|
| Drug | yes | TWOSIDES + RxNorm | 1,916 (1,499 small-molecule) |
| Atom / Bond | yes (small molecules) | RDKit/SMILES | inside GINE already |
| Functional group | yes | SMARTS (5.5M) | weak proxy |
| Scaffold | easy | RDKit Murcko | weak proxy |
| **Metabolic enzyme** (CYP/UGT) | **external** | DrugBank enzymes, FDA/Flockhart CYP tables, PharmGKB | **drug-intrinsic edge** |
| **Transporter** (P-gp/OATP) | **external** | DrugBank transporters | drug-intrinsic edge |
| **Target (protein)** | **external** | ChEMBL, DrugBank targets, DGIdb | drug-intrinsic edge |
| **Pathway** | **external** | Reactome / KEGG (via target→pathway) | drug-intrinsic edge |
| **Mechanism class** (latent or curated) | **derived** | clustering of enzyme/target/pathway memberships | the routing substrate |
| Clinical phenotype (organ group) | yes | keyword groups (5.5M) | endpoint-derived prior only |
| Observed side effect (label) | yes | TWOSIDES MedDRA | **endpoint — never a routing input** |

## Edge types and their leakage class (THE methodological core)
| edge | direction | available | **leakage class** | usable as routing input on strict cold? |
|---|---|---|---|---|
| Drug → Atom/Bond/FG/Scaffold | intrinsic | yes | **SAFE** (one-drug property) | yes (weak) |
| **Drug → Enzyme (substrate/inhibitor/inducer)** | intrinsic | external | **SAFE** | **YES — load-bearing PK key** |
| **Drug → Transporter** | intrinsic | external | **SAFE** | yes (PK) |
| **Drug → Target** | intrinsic | external | **SAFE** | **YES — load-bearing PD key** |
| Target → Pathway | intrinsic | external | **SAFE** | yes (PD) |
| Drug → ClinicalPhenotype | endpoint-derived | yes | weak (derived from O) | prior only, low weight |
| **Drug-pair → DDI-mechanism assertion** | **PAIR-LEVEL** | external (DrugBank DDI, TWOSIDES mechanism notes) | **LEAKY = ANSWER KEY** | **NO — back-door test-outcome leakage** |
| Drug-pair → Observed side effect (O) | pair-level | yes | **the label being predicted** | NO |

### The non-negotiable rule
**Routing inputs must be drug-intrinsic edges only** (Drug→Enzyme/Transporter/Target/Pathway). Any
**pair-level** mechanism/DDI assertion is the answer key: using it on a drug-disjoint cold benchmark is
the exact lineage trap Phase 4 was built to stop. Pair-level DDI tables may be used **only** for *post
hoc explainability / external validation of recovered mechanisms*, never as a model input, and must be
labelled audit-only.

## Buildability verdict
- **Build now (safe, available):** Drug, Atom/Bond/FG/Scaffold, ClinicalPhenotype, Label.
- **Build with external drug-intrinsic data (safe but requires acquisition):** Enzyme, Transporter,
  Target, Pathway, Mechanism-class. *This is the missing backbone of the whole hypothesis* (`09_…`).
- **Approximable (with caveats):** Target via structure→target ML predictors (adds model error; mark
  as approximation, not ground truth).
- **Never include as input:** pair-level DDI/mechanism assertions (leaky); labels as routing source.
