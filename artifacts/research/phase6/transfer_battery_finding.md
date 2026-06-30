# Phase 6.12 — Transfer battery: isolating LEARNED transfer from raw structure across the rare end

> The direct, isolate-transfer test of the common->rare claim. Matched linear head; drug features =
> {structure_only (GNN graph emb), learned_rep (frozen full model), degree (popularity), random}.
> 4 bands x 12 gate-passing strict-cold splits (6 label_blind_random + 6 product_degree_stratified).
> macro-AP, paired bootstrap CIs. Raw: `transfer_battery.json`, `transfer_battery_partial.json`.
> Provenance 2026-06-29.

## Headline numbers (rare end)
On the conservative **degree-stratified anchor** (n=6 splits; rep & structure are frozen features, so
this rep-vs-structure contrast is leak-free):

| band | structure (GNN graph) | learned_rep | degree (popularity) | random floor | DELTA rep-struct (CI) |
|---|---:|---:|---:|---:|---|
| rare | 0.00175 | 0.00726 | **0.069** | 0.00152 | **+0.0055 [+0.0037,+0.0073] excludes_0** |
| serious_rare | 0.00186 | 0.00704 | **0.063** | 0.00151 | **+0.0052 [+0.0011,+0.0095] excludes_0** |

(Pooled over all 12 splits the rep-struct delta is larger and excludes 0 in every band; the random
splits inflate it via the degree confound, so the **stratified anchor above is the honest read**.)

## What the data says (facts, no spin)
1. **There IS robust learned transfer beyond raw structure.** learned_rep beats both raw structure AND
   the random floor on rare and serious-rare, with CIs excluding 0 **even on the degree-balanced
   anchor**. By the isolate-transfer criterion (rep > structure-only => transfer to credit), transfer is
   present and statistically robust.
2. **The molecular GRAPH (raw chemistry / GNN) is at the random floor on the rare end** (0.0019 vs 0.0015
   random; CI of structure-random includes 0). The graph representation does NOT carry rare-signal
   transfer. The rep's advantage therefore comes from the NON-graph modalities (drug name tokens +
   category = drug class), not the molecular bonds.
3. **Popularity dominates by ~9x.** degree (pair-level drug popularity) reaches 0.063-0.069 on the rare
   bands -- ~9x the learned_rep -- on both split types. The observed rare signal is overwhelmingly a
   reporting/popularity artifact. (Caveat: the degree feature uses full-universe pair counts, so it
   carries a mild test-participation leak and its magnitude is an upper bound; this does NOT affect the
   leak-free rep-vs-structure verdict.)

## Phase 6.13 popularity-control + TWO confounds that void the rep>structure reading
Ran (rep+degree) - (structure+degree) with train-only degree. DELTA serious_rare +0.0060
[+0.0009,+0.0114] excludes_0; rare +0.0052 [+0.0028,+0.0072]. BUT both inputs are confounded:
1. **train-only degree is DEGENERATE in a drug-disjoint cold split**: test drugs have ZERO train pairs
   by construction, so train-only degree is constant 0 on the test set -> at the floor (0.0004) trivially,
   not because popularity is uninformative. So it does NOT control popularity here. (Full-universe degree
   = 0.063 is leaky.) => the **magnitude of the popularity confound is UNRESOLVED**, not "dominates ~9x".
2. **the full-data rep is LABEL-LEAKY for cold test drugs**: `rq5_asl_fulldata` was trained on the test
   drugs' own pairs and co-reports, so its rep encodes their label patterns. rep>structure may be
   memorization, not transfer. NOT a clean test. (Graph emb may share this if it was task-fine-tuned.)
=> **Cannot establish transfer OR no-transfer from 6.12/6.13.** Both withdrawn as transfer evidence. The
clean evidence remains the COLD-trained models (repeated_strict): rare skill ~0.003 above floor, explicit
transfer (M8/M9) does NOT beat the base (M3). A clean test needs a COLD-trained rep vs structure.

## Honest verdict on the canonical claim
**UNRESOLVED for "transfer" — 6.12/6.13 confounded (leakage + degenerate control); see above.** An earlier reading of
"rep > structure => transfer" is WITHDRAWN as premature: `degree` still scores 0.063 on the
degree-stratified anchor, so the popularity confound is fully alive in those test labels (stratification
balances the train/test degree *distribution*, not the within-test popularity->O correlation). rep at
0.007 sits between structure (0.0019) and degree (0.063) -- exactly where "rep captures a FRACTION of the
popularity signal" predicts. So rep>structure here is consistent with popularity capture, not transfer.
The discriminating test is whether **rep+degree beats structure+degree** (does rep add anything beyond
structure+popularity?), using **train-only** degree (leak-free) -> Phase 6.13.

## What IS solid and clean (lead with this)
- **The molecular graph / GNN (raw chemistry) sits at the random floor on the rare end** (0.0019 vs
  0.0015; structure-random CI includes 0). This is the clean, hard answer to the chemistry/GNN bet: the
  molecular graph does NOT transfer to rare signals.
- **Popularity dominates everything ~9x** (degree 0.063-0.069 on the rare bands).
- (The attribution of any rep edge to "name/category drug class" is NOT yet measured -- to be decomposed
  in 6.13; do not state it as fact.)

## Consistency with prior work
Matches repeated_strict (M8/M9 explicit-transfer architectures do not beat the M3 base on serious-rare):
the transfer that exists is already captured by the base representation's class features, and the
purpose-built transfer heads add nothing on top.

## Open frontier (not a wall)
The clean axis is still missing: a **rare + clean (adjudicated) outcome** to test whether the transfer is
mechanism (real risk) or class/popularity (reporting). CredibleMeds is clean but common (QT). Rare
adjudicated DDI outcomes are scarce -- itself a finding. Next candidates: pit name/category-only vs
graph-only vs degree to decompose the transfer source; seek a rare clean outcome.
