# Phase 5.75 — Risk Assessment (Deliverable 11)

> No code. Provenance 2026-06-28.

| # | risk | likelihood | impact | evidence | mitigation |
|---|---|---|---|---|---|
| R1 | **No recoverable mechanism signal** in data | medium-high | fatal to H_vision | structure (only in-data proxy) failed (5.5M C); O reporting-biased | the pre-registered MI probe (`13_…`) decides BEFORE building; null ⇒ stop honestly |
| R2 | **Answer-key leakage** via pair-level DDI tables | medium | invalidates any "win" | Phase-4 lineage discipline | hard rule: drug-intrinsic inputs only; DDI tables quarantined audit-only |
| R3 | **Annotation coverage/bias** (well-studied drugs over-annotated) | high | scope-limits + optimistic | DrugBank/ChEMBL coverage skew | report annotated-core coverage; claim only on annotated subset; never impute "no role" |
| R4 | **Indication confounding** (malignancy 41%) faking a win | high | false positive | Phase 5.5M | exclude/flag malignancy; only causal de-confounding (O3) may claim it |
| R5 | **AUPRC ceiling persists** despite routing | high | H_literal stays refuted | ~1–2 pos/label, routing can't create positives | move metric to mechanism-level retrieval; AUPRC secondary/honest-negative |
| R6 | **Mechanism ≈ structure collinearity** ⇒ no gain over 5.5M | medium | repeats prior negative | enzyme substrates share pharmacophores | probe measures *residual* MI after removing structure |
| R7 | **Causal identification impossible** (O3) | high (for O3) | O3 undeliverable | observational TWOSIDES, no interventions | treat O3 as research bet, not a milestone; lead with O2 |
| R8 | **Idiosyncratic events unroutable** (HLA/iDILI) | certain (subset) | bounded scope | immunologic ADRs lack PK/PD interaction | model outputs "no mechanism"; those labels stay at floor (honest) |
| R9 | **Reviewer rejection** for "yet another transfer model" | medium | publication | NeurIPS/Nature skepticism | lead with the probe + interpretability + honest negatives, not AUPRC |
| R10 | **Sunk-cost pressure to ship a 3rd doomed run** | medium | integrity | the whole "rescue" framing invites it | three load-bearing conditions gate any build; null probe ⇒ no build |

## Aggregate risk posture
The dominant risks (R1, R5, R6) are **scientific, not engineering**, and are exactly the ones the
pre-registered probe converts from speculation into a decision. The program is **safe to specify**
(this phase) and **unsafe to build** until external data + a positive probe + a mechanism-level metric
are all in hand.
