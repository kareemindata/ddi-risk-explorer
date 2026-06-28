# Phase 5.75 — Routing Taxonomy by Scientific Commitment (Deliverable 4)

> No code. Provenance 2026-06-28. Organised by *scientific* axes, not neural-network plumbing —
> because most "different" architectures are the same scientific object.

## Three axes that actually distinguish routing approaches
- **Axis A — mechanism source:** how is "mechanism" obtained?
  - A1 **latent-inferred** (clustered from the data itself, unsupervised);
  - A2 **externally-annotated** (drug→enzyme/target/pathway from biomedical KBs).
- **Axis B — routing key:** what variable decides relevance?
  - B1 structure (Morgan/MACCS/GINE) · B2 enzyme/transporter role (PK) · B3 target/pathway (PD) ·
    B4 clinical-phenotype prior.
- **Axis C — routing substrate:** what does a pair attend over?
  - C1 **training exemplars** (retrieval/memory over past pairs) · C2 **latent prototypes**
    (learned cluster centroids) · C3 **external KG nodes** (enzyme/target/pathway entities).

## The honest collapse (brutal candor the phase asks for)
The user's ten example paradigms reduce, scientifically, to **few distinct objects**:
- **prototype routing, memory routing, mixture-of-experts, cross-attention routing, dynamic sparse
  routing** are all **soft/sparse attention over a candidate set** — they differ only in implementation
  (centroids vs stored exemplars vs expert MLPs vs attention weights vs top-k gating). Same science.
- **graph retrieval, subgraph routing, hypergraph routing** are all **graph-structured retrieval** —
  differing in the granularity of the retrieved unit (node vs subgraph vs hyperedge).
- **causal routing** is the only one making a *distinct scientific commitment* (interventional/
  confounding-aware), and it is the hardest to satisfy from observational TWOSIDES.

→ The scientifically meaningful design choice is **not** "which attention variant" but **(A) where does
mechanism come from, and (B) what is the routing key** — i.e. *the latent-vs-external and the
structure-vs-PK/PD-target decisions*. Everything else is engineering.

## What 5.5M was, in this taxonomy
MB2 = **A1 (latent, but actually structure-derived) · B1 (structure) · C2/C1 (anchor logits)**. It is
the *bottom-left* of the space — exactly the cell already proven inert. The untested, scientifically
interesting cells are **A2 · B2/B3 · C3** (externally-annotated mechanism, PK/PD key, KG-node
substrate).

## Implication
Do not enumerate ten architectures and pick the fanciest. Pick a **cell of (A,B,C)**:
- the *only* cell with a biological warrant that 5.5M did not already refute is
  **A2 (external) × B2∧B3 (enzyme + target/pathway) × C3 (KG nodes) [or C2 prototypes seeded by KG]**;
- it is also the cell that **requires external data** and is **gated by the recoverability probe**.
Architecture is downstream of this scientific choice (`10_…`).
