# Strict Cold Split — Feasibility (Phase 3.5)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · script
> `scripts/phase3_5_build_strict_cold_split.py`. Selection criteria were **PREDECLARED in code before
> any candidate was evaluated** (no performance in the loop).

## Is strict cold viable? **Yes.**

A true strict drug-disjoint cold split exists with non-trivial power: all drug/pair overlaps = 0,
**test 4,439 pairs**, **valid 4,323 pairs**, **serious_rare_test_evaluable 478**, trainable labels
11,922 (95% of reachable), non-graph products in train and test. No feasibility warnings fired.

## Candidate sweep (24 = 4 ratios × 2 modes × 3 seeds)

- **Gate-passing: 12** — all of ratio **A (70/15/15)** and **C (75/10/15)**.
- **Gate-failing: 12** — all of **B (80/10/10)** and **D (85/5/10)**: with only 10% test drugs,
  test pairs collapse to ~1,700–2,900 (< 3,000), because retained test pairs scale ≈ (test-drug
  fraction)². 15% test is the smallest ratio that keeps test power.
- Feasibility gate (predeclared): `test_pairs≥3,000 AND valid_pairs≥1,000 AND non-graph in
  train+test`. Report-only targets: `serious_rare_test_evaluable≥100`, `trainable≥50% reachable`.

## Selected reference materialization

**A_70_15_15 · label_blind_random · seed 123** — by the predeclared rule *max
serious_rare_test_evaluable, then trainable_label_count, then prefer stratified, then lowest seed*
among gate-passing candidates. `serious_rare_test_evaluable=478` is the most clinical-tail power.

## ⚠️ The single split is NOT the benchmark — the repeated set is

Two disclosures make this honest:

1. **Single-split optimism (large).** Across the 12 gate-passing splits,
   `serious_rare_test_evaluable` ranges **137–478 (mean 277)** — a **>3× swing**. A single split can
   badly mislead. → **The Phase-4+ cold CLAIM must be reported as mean±CI across the gate-passing
   splits**, with seed 123 demoted to a *reference materialization for wiring only*.
2. **Coverage–difficulty confound (real).** `serious_rare_test_evaluable` correlates with
   `test_mean_degree` at **r = 0.911**: splits with more serious-rare-evaluable labels also have
   **higher-degree (more-reported) test drugs**, i.e. they are *easier*. The chosen seed 123 sits on
   the higher-coverage/easier end (test_mean_degree 46,937 vs the harder stratified splits ~40,000).
   → A strict result on seed 123 alone would be **optimistic**; the repeated set (which includes the
   harder, product-balanced `product_degree_stratified` splits, sr 137–236) is the honest benchmark.

**Recommended operationalization:** repeated strict-cold evaluation over **all 12 gate-passing
splits** (or a predeclared k-fold drug-block design), reporting mean±CI; treat the
`product_degree_stratified` splits as the conservative (harder) anchor.

## Power limitations that remain

- **Serious-rare on a strict both-unseen split is scarce** (478 on the easy reference; as low as 137
  on the harder stratified splits). Per-label serious-rare AUPRC will be **noisy / underpowered** —
  consistent with the project's serious-rare noise-floor thesis, not a defect to hide.
- valid is small (4,323 pairs) but drug-disjoint — adequate for early stopping, not for a second
  evaluation.
- 45% of pairs are withheld (cross-partition); strict cold trades coverage for disjointness.

## Claims this split SUPPORTS (later, with CIs)

strict drug-disjoint evaluation · both-drugs-unseen generalization · no train/test drug overlap ·
no-drop full clinical product universe under strict cold · serious-rare **signal triage** under a
harder inductive benchmark (as ranking, per the observation model).

## Claims it does NOT support

clinical DDI detector · causal adverse-event prediction · calibrated clinical probability · clinically
validated serious-rare prediction · any serious-rare superiority without multi-split CIs.

## Verdict

**Strict cold is viable as the PRIMARY benchmark, operationalized as repeated evaluation over the 12
gate-passing splits (semi-cold demoted to secondary).** The single reference split must never be the
headline; the seed variance and degree confound above are why.
