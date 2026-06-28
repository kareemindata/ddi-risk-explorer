# Phase 5.75 — Strongest & Weakest Scientific Arguments + Adversarial Attacks (Deliverable 8)

> No code. Every attack carries evidence, not opinion. Provenance 2026-06-28.

## Strongest arguments FOR mechanism-aware routing
- **S1 (biology).** PK (shared CYP/transporter) and PD (shared target/pathway) are the textbook
  generators of clinical DDIs. Routing on them is the *only* transfer axis with a mechanistic warrant.
- **S2 (it explains the prior negatives).** Structure ≠ shared-enzyme/target (ketoconazole vs
  ritonavir both inhibit CYP3A4 yet are dissimilar). So 5.5M's failure is **predicted** by this
  framework — a theory that explains your own negative result is stronger than one contradicted by it.
- **S3 (the sparsity arithmetic).** Per-label serious-rare has ~1–2 train positives → uninferable.
  Pooling ~1,098 serious-rare labels into ~20–60 mechanism classes raises effective positives/class by
  1–2 orders of magnitude (`10_…`) — the *only* identified route past the ceiling that doesn't fabricate data.
- **S4 (leakage-safe).** Drug-intrinsic enzyme/target annotations are one-drug properties → no
  pair-level answer-key leakage on strict cold (unlike DDI tables).
- **S5 (interpretability).** A mechanism route ("predicted via shared CYP3A4 substrate/inhibitor")
  is clinically auditable — a Nature-Medicine-grade asset the AUPRC story never had.

## Weakest points / adversarial attacks (with evidence)
- **A1 — "The dataset lacks mechanism signal."** *Evidence:* TWOSIDES has no mechanism annotations; O
  is reporting-biased; structure (the only in-dataset mechanism proxy) already failed (5.5M, verdict
  C). *Rebuttal is not assertion — it is a TEST:* the pre-registered mutual-information recoverability
  probe (`13_…`). If MI(shared-mechanism ; observed serious-rare co-report | train) ≈ 0, **the
  hypothesis is dead, proven information-theoretically.** This is the single most important attack and
  we concede it could end the program.
- **A2 — "Mechanism membership is collinear with structure → no gain over 5.5M."** *Evidence:*
  partially true (enzyme substrates share pharmacophores). *Test:* condition the probe on residual MI
  *after* removing structural similarity; only the non-structural mechanism signal can rescue the claim.
- **A3 — "External annotation is sparse & biased."** *Evidence:* DrugBank/ChEMBL over-annotate
  well-studied drugs; many of the 1,499 small molecules (and all 417 non-graph) lack targets/enzymes.
  *Consequence:* routing only applies to an annotated subset → scope-limited claim, not full-universe.
- **A4 — "Serious-rare events are often idiosyncratic (HLA, idiosyncratic DILI) — no shared
  enzyme/target.** *Evidence:* immunologic/idiosyncratic ADRs lack a PK/PD interaction mechanism.
  *Consequence:* routing is biologically inapplicable to a fraction of serious-rare; the model must
  output "no mechanism," and those labels remain at the floor — an honest scope boundary.
- **A5 — "Indication confounding (malignancy 41%) will fake a win."** *Evidence:* Phase 5.5M. *Guard:*
  exclude/flag indication-confounded labels; only de-confounded routing (O3) can claim them.
- **A6 — "Even with signal, the AUPRC ceiling holds."** *Evidence:* routing reroutes, it cannot create
  positives; H_literal likely stays refuted. *Concession:* yes — which is why evaluation must move to
  mechanism-level retrieval, not serious-rare AUPRC.
- **A7 — "Causal identification from observational TWOSIDES is impossible."** *Evidence:* no
  interventions, heavy confounding. *Consequence:* O3 (causal) is a research bet, not a deliverable.

## Net
The framework is **biologically strong and self-consistent** (S1–S5) but **empirically unproven and
possibly unprovable on this data** (A1–A2 are decisive and testable). The blueprint therefore stakes
the entire next step on the recoverability probe, not on faith.
