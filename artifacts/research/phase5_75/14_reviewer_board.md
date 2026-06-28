# Phase 5.75 — Hardest-Reviewer Board (attack the new direction, then answer)

> No code. Each venue attacks; the orchestration answers. Provenance 2026-06-28.

| venue | strongest attack on mechanism-routing | orchestration answer |
|---|---|---|
| **Nature Medicine** | "Observed-signal triage is not clinical utility; ~0.003 AUPRC is useless at the bedside." | Agreed — H_literal is refuted and never claimed clinical use. The contribution is a mechanism-**interpretable** triage hypothesis + benchmark; clinical value is explicitly out of scope (Phase forbids it). |
| **Nature Biotechnology** | "No wet-lab/mechanistic validation; mechanisms are inferred from KBs." | We never assert in-vivo causation; mechanisms are drug-intrinsic KB annotations used as *routing keys*, validated post hoc against held-out audit-only DDI tables — a computational hypothesis, labelled as such. |
| **Nature Machine Intelligence** | "This is MoE/attention rebranded as biology." | The taxonomy (`04_…`) openly collapses the attention variants; the *scientific* novelty is the routing **key** (PK/PD enzyme/target, not structure/frequency) and the **mechanism-as-unit reframing**, not the gating mechanism. |
| **NeurIPS** | "Where is the win? Prior phases are all negatives." | We pre-register a decision (`13_…`): build only if residual mechanism MI > 0. A principled negative on a real benchmark + an information-theoretic salvageability test is a contribution; we do not promise a number. |
| **ICML** | "n=3 splits, sparsity ceiling — underpowered; any gain is noise." | Conceded for the label metric — that is *why* we move the unit to mechanism (1–2 OoM more effective positives) and the metric to mechanism retrieval; AUPRC stays secondary/honest-negative. |
| **ICLR** | "Routing collapses to structure (your own MB2 failed)." | The probe residualises structure (attack A2); only *non-structural* mechanism MI can justify building. If it's structural, we stop. |
| **AAAI** | "Heterogeneous KG adds complexity for unproven benefit." | Complexity is gated: the KG is built only after the cheap probe passes; interpretability (auditable routes) is the justification, not raw accuracy. |
| **Bioinformatics** | "External annotations are incomplete/biased; coverage will be poor." | Acknowledged (R3): claims restricted to the annotated small-molecule core with reported coverage; non-graph + unannotated drugs handled by fallback, never imputed. |
| **JAMIA** | "TWOSIDES reporting bias + indication confounding (malignancy) will mislead." | Built-in guards: observation model O≠Y\*; malignancy/indication flag; causal de-confounding required (O3) before any confounded-label claim. |
| **Clinical Pharmacology** | "PK/PD is textbook — what's new beyond a DDI lookup?" | The novelty is *learning to route unseen drug pairs to mechanisms under strict drug-disjoint cold* without pair-level DDI tables — i.e. generalising mechanism assignment to novel drugs, not looking up known interactions. |

## Board consensus (orchestration synthesis)
No reviewer's attack is fatal to the **specification**; several are fatal to the **old AUPRC framing**
(which we abandon). The direction survives review **only** in its reframed, probe-gated,
interpretability-first form — and only if external biology is obtained. Reviewers would reject a third
"transfer beats ASL" paper; they would consider a "mechanism-recoverability + interpretable routing +
honest benchmark" paper.
