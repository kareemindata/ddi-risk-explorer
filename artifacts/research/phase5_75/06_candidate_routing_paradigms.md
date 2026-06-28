# Phase 5.75 — Candidate Routing Paradigms (Deliverable 6)

> No code, no implementation. Ten paradigms evaluated on: scientific plausibility · medical
> justification · expected failure mode · required data · strict-cold compatibility · interpretability
> · compute · leakage risk · likelihood of supporting H_vision. Scored in `07_decision_matrix.csv`.
> **Collapse note (`04_…`):** several are the same scientific object; flagged below.

1. **Latent mechanism clustering + prototype routing (A1·B-mixed·C2).** Cluster pairs into latent
   "mechanisms" from available features; route to prototype experts. *Failure:* with only structure
   available, latent clusters ≈ structural clusters = 5.5M reincarnated. Plausible only if clustering
   ingests external enzyme/target features. *Collapses with MoE/memory.*
2. **External-KG mechanism experts (A2·B2∧B3·C3).** Drug→enzyme/target/pathway from KBs define
   mechanism nodes; experts pooled over same-mechanism positives; router scores pair→mechanism from
   drug-intrinsic memberships. *The biologically correct cell.* *Failure:* external annotation
   sparse/biased; idiosyncratic events unroutable. Requires external data + probe.
3. **Graph retrieval over a heterogeneous KG (A2·B2∧B3·C3, retrieval substrate).** For a new pair,
   retrieve k nearest mechanism subgraphs (shared enzyme/target neighbourhoods). *Same science as 2*,
   retrieval rather than parametric experts; better interpretability, higher latency.
4. **Subgraph / hypergraph routing.** Route over shared metabolic/target subgraphs (hyperedge =
   enzyme connecting many substrates). *Collapses with 3* (granularity variant); strong
   interpretability; engineering cost.
5. **Cross-attention pair↔mechanism.** Pair representation attends over mechanism-node embeddings.
   *Collapses with 2* (attention is the gating implementation). No new science.
6. **Dynamic sparse routing / top-k gating.** Selective activation of few mechanisms. *Implementation
   detail of 2/5*, not a distinct paradigm; valuable for interpretability/efficiency.
7. **Mixture-of-mechanism-experts (MoE).** *Collapses with 2.* Distinct only if experts are
   *mechanism-defined* (good) rather than data-clustered (bad).
8. **Memory/exemplar routing (C1).** Attend over stored training pairs sharing a mechanism. *Collapses
   with 3.* Risk: on strict cold the unseen drugs have no stored exemplars unless keyed by
   drug-intrinsic mechanism (then fine).
9. **Causal routing (the only distinct extra commitment).** Model mechanism as a confounder/mediator;
   route via estimated causal pathways, de-confounding indication (malignancy). *Most rigorous, most
   reviewer-proof IF feasible*; but observational TWOSIDES + missing mechanism data make identification
   very hard. High value, high risk.
10. **Hybrid: external-KG mechanism prototypes + causal de-confounding readout.** 2 ⊕ 9: route by
    drug-intrinsic mechanism, then de-confound the label readout for indication. Best scientific
    story; highest data + methodological burden.

## Distinct scientific objects after collapse
- **O1 = latent-structure routing** (1, ≈5.5M) — already refuted.
- **O2 = external-mechanism routing** (2,3,4,5,6,7,8 — parametric vs retrieval vs hyper variants) —
  *the untested, biologically-warranted family*.
- **O3 = causal mechanism routing** (9,10) — distinct, rigorous, hardest.

The real decision is **O2 vs O3 (and which O2 substrate)** — conditioned on external data + the probe.
