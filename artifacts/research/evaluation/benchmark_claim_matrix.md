# Benchmark Claim Matrix (Phase 4E)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. Defines exactly what
> each benchmark may and may not support. Machine-readable: `allowed_forbidden_claims.csv`.

## Primary: strict drug-disjoint cold, repeated over 12 gate-passing splits
- **Allowed (later, with evidence):** drug-disjoint inductive evaluation · both-drugs-unseen
  generalization · harder no-drop benchmark · serious-rare **observed-signal triage** under unseen
  drugs.
- **Forbidden (until proven):** clinical causality · validated DDI detector · calibrated AE
  probability · clinical prescribing · **serious-rare superiority without multi-split CI**.
- **Required:** mean±CI over the 12 splits; bands recomputed per split; full schema denominators.
- Thesis cold-generalization: **YES** (with multi-split CI). Clinical: **NO**.

## strict cold — reference split (A_70_15_15/random/s123)
Wiring / example tables only. **Forbidden:** any headline or generalization claim from this single
split (single-split optimism; degree confound r=0.91).

## strict cold — product-stratified
Conservative (harder) robustness anchor; report separately from the easier random splits.

## Secondary: semi-cold (≥1-unseen-drug, pair-disjoint)
**Allowed:** pair-novel inductive; realistic deployment mix. **Forbidden:** "drug-disjoint",
"fully cold", "both-unseen generalization". Must be labelled **"≥1-unseen-drug inductive"** (92.8%
of test pairs have a seen partner).

## Retired: old semi-cold both-unseen subset (3,906 pairs)
Superseded by the purpose-built strict test (4,439). Usable only as a legacy statistic.

## Sanity: warm Decagon-style frequent balanced (964 / freq≥500)
Matched-protocol comparison to Decagon only. **Forbidden:** comparing its balanced AUPRC to
strict-cold natural-imbalance AUPRC; any cold claim. (771 serious-rare ≠ 964 frequent — Phase 2.5.)

## Ablation: graph-only
Narrow molecular ablation; **never** the main no-drop system (deletes 54,100 non-graph pairs).

## Non-negotiable
**Strict cold CAN support:** drug-disjoint inductive eval · both-drugs-unseen · harder no-drop
benchmark · serious-rare observed-signal triage under unseen drugs.
**Strict cold CANNOT yet support:** clinical causality · validated DDI detector · calibrated AE
probability · clinical prescribing · serious-rare superiority without multi-split CI.
