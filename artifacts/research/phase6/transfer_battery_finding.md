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

## Honest verdict on the canonical claim
**Partially and narrowly supported, with the source relocated and the magnitude small.**
- Supported: a representation trained on the (common-dominated) full signal transfers information that
  helps the rare/serious-rare end beyond raw structure and beyond chance, robustly, even under degree
  control. This is real and is the first leak-free, paired-CI evidence FOR a transfer effect.
- Relocated: the transfer is NOT carried by the molecular graph / chemistry (which is at the floor on the
  rare end) -- it is carried by drug-class signal in name/category features. The specific chemistry/GNN
  bet is not what helps rare.
- Bounded: the effect is tiny in absolute AP (~0.007) and is dwarfed ~9x by reporting popularity; and
  the outcome is the reporting-biased O, so "helps predict observed co-reports" is not yet "helps predict
  true rare risk Y*".

## Consistency with prior work
Matches repeated_strict (M8/M9 explicit-transfer architectures do not beat the M3 base on serious-rare):
the transfer that exists is already captured by the base representation's class features, and the
purpose-built transfer heads add nothing on top.

## Open frontier (not a wall)
The clean axis is still missing: a **rare + clean (adjudicated) outcome** to test whether the transfer is
mechanism (real risk) or class/popularity (reporting). CredibleMeds is clean but common (QT). Rare
adjudicated DDI outcomes are scarce -- itself a finding. Next candidates: pit name/category-only vs
graph-only vs degree to decompose the transfer source; seek a rare clean outcome.
