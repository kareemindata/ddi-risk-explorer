# Phase 5.75 — Is the Original PhD Vision Scientifically Salvageable? (Deliverable 12 — brutally honest)

> No code. The conclusion the whole phase exists to deliver. Provenance 2026-06-28.

## Separate the two claims — they have OPPOSITE verdicts
### H_literal — "knowledge transfer rescues serious-rare AUPRC under strict drug-disjoint cold"
**REFUTED, and provably so — do not keep trying.**
- Empirically: frequency transfer (M9) and molecular/structure transfer (MB1/MB2) both failed;
  MB1≈MB2≈M9≈M3; ID/loss don't help; sr labels with AP>0.05 ≈ 7–8/478.
- Structurally: the ceiling is **label sparsity (~1–2 train positives per serious-rare label)**.
  Routing/transfer **reroutes** existing signal; it **cannot manufacture positives**. No router beats
  an information ceiling on the *label* metric.
- This is not "we haven't found the right model yet." It is a property of the data + the metric. The
  pre-registered probe (`13_…`) provides the *positive proof* of impossibility if its residual MI is null.

### H_vision — "knowledge in DDI prediction should flow along biological MECHANISMS"
**CONDITIONALLY SALVAGEABLE — but only by changing the problem, and only if three things hold.**
Salvageable as a **reframed program**, NOT as a rescue of the old metric:
1. **Change the unit of prediction from label to mechanism** (the arithmetic in `10_…` is the only
   identified way past the sparsity ceiling — pooling ~1,098 labels into ~20–60 mechanism classes
   raises effective positives/class by 1–2 orders).
2. **Inject external drug-intrinsic mechanism knowledge** (enzyme/target/pathway), because the *only*
   in-dataset mechanism proxy is structure, which is already proven inert (5.5M). Pair-level DDI
   tables are forbidden (leakage).
3. **Pass the pre-registered recoverability probe** (residual mechanism↔signal MI > 0, biologically
   coherent, on the annotated core).
**All three are load-bearing. Absent any one, H_vision is NOT salvageable from available data (verdict
E), and that is the honest end-state — proven scientifically (null MI), not merely "unbeaten."**

## The brutally honest bottom line
- The project's **original framing — "transfer common→rare to rescue serious-rare numbers" — is dead.**
  Pretending otherwise would be scientific misconduct given Phases 5/5.5M.
- The project's **deeper scientific question — mechanism-aware knowledge flow — is alive but unproven,
  and is gated, not green-lit.** It is worth exactly one pre-registered probe, after acquiring external
  drug-intrinsic biology. If the probe is null, the answer "the dataset cannot support mechanism
  routing" is itself a **publishable, PhD-grade scientific result** (an information-theoretic negative
  on a real benchmark).
- Either way, the **defensible PhD contribution already exists** and does **not** depend on a positive:
  (i) the **strict drug-disjoint no-drop benchmark**; (ii) a **rigorous chain of honest negatives**
  showing serious-rare DDI signal triage hits a sparsity ceiling robust to frequency transfer,
  molecular transfer, loss choice, and drug identity; (iii) the **observation-model + claim-gating
  methodology**. That is a stronger, more honest thesis than an overfit AUPRC win.

## One-line verdict
**Literal hypothesis: refuted (provably). PhD vision: salvageable only as a mechanism-prediction
reframing contingent on external drug-intrinsic biology + a positive pre-registered probe — otherwise
prove the information-theoretic negative and let the benchmark + the honest negatives be the thesis.**
