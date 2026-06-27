# Repeated Strict-Cold Reporting Standard (Phase 4A/4B)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. The protocol every
> future strict-cold result must follow. Detailed rationale: `repeated_strict_cold_protocol.md`.

## Five reporting levels (every strict-cold experiment reports all that apply)

1. **Reference split** — `A_70_15_15 / label_blind_random / seed 123`,
   `evaluated_split = strict_drug_disjoint_cold_reference`. Wiring / example tables ONLY. Never a
   standalone headline.
2. **Repeated strict-cold aggregate (PRIMARY)** — all **12 gate-passing** splits,
   `evaluated_split = strict_drug_disjoint_cold`, reported **mean ± 95% CI**. This is the headline
   once models run.
3. **Product-stratified conservative anchor** — the stratified gate-passing splits,
   `evaluated_split = strict_drug_disjoint_cold_product_stratified`. Reported **separately** (harder,
   lower-coverage; the random splits are the easy end — degree confound r=0.91).
4. **Old semi-cold (secondary)** — `semi_cold_at_least_one_unseen_pair_disjoint`. Labelled
   "≥1-unseen-drug inductive", never strict/drug-disjoint.
5. **Warm Decagon-style (sanity)** — `frequent_balanced_benchmark`. Not comparable to strict-cold
   natural-imbalance AUPRC.

## Mandatory caveats on every strict-cold table

- single split is insufficient (serious_rare_test_evaluable swings 137–478 across the 12);
- the selected high-coverage seed is *easier* (degree confound r=0.91);
- strict has fewer retained pairs (45% withheld as cross-partition);
- **478 strict serious-rare ≠ 771 semi-cold serious-rare** (bands recomputed on a smaller train).

## Statistical rule

No strict-cold superiority claim without **paired mean±CI across the 12 splits** vs the relevant
baseline; CI must exclude the baseline. (Carries the Phase-2/3 "no superiority if CI⊇0" rule.)
