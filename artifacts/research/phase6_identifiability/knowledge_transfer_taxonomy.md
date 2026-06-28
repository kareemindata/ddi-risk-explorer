# "What exactly is the knowledge being transferred?" — evidence-mapped taxonomy

> Premise accepted: a negative on an *implementation* of knowledge transfer does NOT falsify the
> knowledge-transfer *hypothesis*. The claim stands; the question becomes **which knowledge**. This
> table maps each candidate "knowledge" type to what the project has ALREADY tested. Provenance
> 2026-06-29. No new experiments — this is a re-reading of Phases 5–6.0 against the candidate list.

## The key correction this table forces
The candidate-knowledge examples usually given — *aromatic ring, tertiary amine, lipophilicity,
electron donor, H-bond pattern, molecular fragments, pharmacophore* — are all **chemistry/structure**.
The project has now shown, twice and independently, that **chemistry knowledge is (a) already encoded
and (b) insufficient for the rare labels.** So answering "what is the knowledge" with those examples
lands on **already-falsified ground**. The only candidate that is both *untested* and *not chemistry*
is **mechanism** (PK/PD shared enzyme/target/pathway) — which is exactly NOT in the usual list.

## Candidate knowledge types × evidence
| candidate "knowledge" | what it concretely is | transferred? where | evidence | STATUS |
|---|---|---|---|---|
| **weights / logits / heads** | common-head trunk → rare heads (task parameters) | **YES — M8 (Stage-3B `warm_start_band`), M9 (`warm_start_from_common`)** | M8≈M3, M9≈M3 on serious-rare; M9 *hurts* common micro −0.063 | **FALSIFIED** (this is "transfer task parameters", exactly your point) |
| **molecular fragments / functional groups** (aromatic, amine, halogen, H-bond, lipophilicity) | explicit chemistry as pair features | **YES — MB1** (Tanimoto + descriptors + functional-group co-occurrence) | MB1≈M3 on held-out (Δ CI⊇0, mean negative) | **FALSIFIED as a transferred feature** |
| **embeddings / graph motifs / pharmacophore** | the GINE structural embedding + scaffold | implicitly in every model; probed directly | Phase 6.0: chemistry decodable (FG 0.72, scaffold purity 0.64) **but R is a lossy SUBSET of structure** (ΔAUROC(R−ECFP)=−0.207; 0/24) | **ENCODED but INSUFFICIENT** |
| **relation prototypes / interaction templates — keyed on STRUCTURE** | rare label borrows from structurally-similar common-label logits | **YES — MB2** (molecular-anchor transfer, per-label gate) | MB2−MB1 ≈ 0 (gate→0): adds nothing | **FALSIFIED** |
| **relation prototypes / interaction templates — keyed on MECHANISM** | rare label borrows from common labels that share a **PK/PD mechanism** (CYP/target/pathway) | **NO — never tested** | requires drug-intrinsic mechanism labels that are **absent in-project** | **UNTESTED — the viable frontier (but gated)** |
| **attention** | soft routing over candidates | NO (MB2 gate is a degenerate form) | substrate is structure → same insufficiency expected | UNTESTED; **routes the same insufficient signal** |
| **uncertainty / feature-importance** | calibrated confidence / saliency transfer | NO | does not add the missing mechanism information | UNTESTED; **low prior** (a transfer mechanism, not new knowledge) |

## The two-wall reading (why even the viable frontier is bounded)
"Transfer the right *knowledge*" fixes the **feature side**. But the project has a **second, separate
wall on the outcome side**:
- **Feature wall (your point, correct):** we transferred parameters/structure, not mechanism. Fixable
  in principle by transferring *mechanism* knowledge — **IF** mechanism labels are obtained (external,
  drug-intrinsic; see identifiability audit).
- **Outcome wall (independent):** the rare labels have ~1–2 observed positives each, and the outcome is
  the **reporting-biased proxy `O`, not the true event `Y*`**. No knowledge transfer — however correct
  — creates outcome observations or de-biases `O`. So even perfect mechanism knowledge can only be
  validated as a **mechanism-pooled** estimand, never as per-label rare-event prediction, and never as
  clinical truth (`Y*` unobservable). (Analogy: you can transfer the perfect *way of thinking*, but if
  the rare exam has 1–2 noisily-graded questions, you still cannot *prove* the student learned it.)

## Net (the precise restatement of the claim)
- **Do NOT concede the hypothesis.** Correct — the negatives falsify implementations.
- **DO retarget "knowledge" from chemistry → mechanism.** The chemistry forms (your examples) are the
  *falsified* ones; the *only* untested viable knowledge is mechanism-grounded interaction templates /
  relation prototypes — which need external drug-intrinsic biology.
- **AND separate the two walls.** "What is the knowledge" is the right question for the **feature** wall;
  it does not touch the **outcome** wall (sparsity + `Y*` unobservable), which bounds what any transfer
  can ever *validate* on this data.
