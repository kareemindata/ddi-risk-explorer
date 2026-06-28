# Phase 5.75 — Mechanism-Aware Knowledge Routing: Scientific Blueprint (index)

> Chief-Scientist deliverable. **No code, no training, no paper edits, no Phase 6.** Provenance
> 2026-06-28. A blueprint that redesigns the scientific direction and decides, brutally honestly,
> whether the PhD vision is salvageable.

## The one-paragraph thesis
Phases 5/5.5M refuted two *implementations* (frequency transfer, molecular/structure transfer), not the
hypothesis — but they exposed the real wall: **serious-rare DDI signal hits a label-sparsity information
ceiling, and structure ≠ mechanism.** Clinical DDIs are **PK/PD (shared enzyme/transporter or shared
target/pathway)**, so the only scientifically warranted transfer axis is **mechanism**, which is **not
in TWOSIDES and not derivable from SMILES**. The salvage is to **change the unit of prediction from
label to mechanism** (1–2 OoM more effective positives per class), inject **external drug-intrinsic**
enzyme/target/pathway knowledge (pair-level DDI tables forbidden = leakage), and **gate the whole
program on a pre-registered mutual-information recoverability probe**. If the probe is null, the
hypothesis is dead — proven information-theoretically, not just unbeaten — and the benchmark + the
chain of honest negatives is the thesis.

## Deliverable map
| # | deliverable | file |
|---|---|---|
| — | implementation-vs-hypothesis falsification (document first) | `00_implementation_vs_hypothesis_falsification.md` |
| 1 | scientific hypothesis redesign | `01_hypothesis_redesign.md` |
| 2 | mechanism-aware routing framework + multi-source dependency graph | `02_mechanism_routing_framework.md` |
| 3 | biological justification | `03_biological_justification.md` |
| 4 | complete routing taxonomy | `04_routing_taxonomy.md` |
| 5 | knowledge-graph blueprint + leakage classification | `05_knowledge_graph_blueprint.md` |
| 6 | candidate routing paradigms (10, with collapse) | `06_candidate_routing_paradigms.md` |
| 7 | comparison / decision matrix | `07_decision_matrix.csv` |
| 8 | strongest & weakest arguments + adversarial attacks | `08_strongest_weakest_arguments.md` |
| 9 | required missing biological knowledge | `09_required_missing_biology.md` |
| 10 | recommended architecture + reframing arithmetic | `10_recommended_architecture.md` |
| 11 | risk assessment | `11_risk_assessment.md` |
| 12 | salvageability verdict (brutally honest) | `12_salvageability_verdict.md` |
| — | PRE-REGISTERED recoverability probe (the decisive gate) | `13_mechanism_recoverability_probe_PREREGISTERED.md` |
| — | hardest-reviewer board (10 venues) | `14_reviewer_board.md` |

## Bottom line (verdict)
- **H_literal (transfer rescues serious-rare AUPRC under strict cold): REFUTED, provably.**
- **H_vision (mechanism-aware knowledge flow): conditionally salvageable** as a mechanism-prediction
  reframing — gated on (1) external drug-intrinsic mechanism data, (2) a positive pre-registered MI
  probe, (3) mechanism-level evaluation. **Absent any one → not salvageable from available data
  (verdict E), and that negative is itself a valid scientific result.**
- **No third doomed training run.** The next authorised step is data acquisition + the probe, not a model.
