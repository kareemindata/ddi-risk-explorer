# Full inventory of findings — status + paper potential (for the owner to decide)

> Honest accounting of everything established Phases 5–6.20. Each item: what, status (SOLID / HEDGED /
> WITHDRAWN), evidence, and standalone-paper potential. Provenance 2026-06-30.

## A. SOLID, leak-checked findings (citable as-is)

| # | Finding | Evidence | Standalone paper? |
|---|---|---|---|
| F1 | **Strict drug-disjoint cold benchmark** (both drugs unseen; 12 gate splits; degree-stratified anchor) | Phases 3.5–5; `repeated_strict`, `strict_cold_split` | **Resource paper possible** (data descriptor), or core of flagship |
| F2 | **Spontaneous-report DDI signal is popularity-confounded** | TWOSIDES: degree dominates every band; QT slice mech AUROC 0.533 vs structure+degree 0.856 (6.8) | **Core of flagship** (the diagnosis) |
| F3 | **Molecular graph / GNN is at the random floor on the rare end** | structure 0.0019 vs random 0.0015 serious-rare, leak-free (6.12) | Section of flagship (clean negative on chemistry→rare) |
| F4 | **Common→rare TRANSFER does NOT help (rigorous, ~18 ways)** | M9−M3 +0.00023 incl.0 (Ph5); DrugBank 4 recipes all fail (6.14/15); selective died (6.17); target died (6.19); meta −0.107 (6.20) | **Core of flagship** (the main negative result) |
| F5 | **Structure predicts mechanism** | structure→CYP ~0.75, →hERG ~0.79 (6.2) | Supporting (QSAR, expected) |

## B. HEDGED / contextual findings (real, but need caveats — weaker alone)

| # | Finding | Caveat | Standalone paper? |
|---|---|---|---|
| F6 | **Clean vs dirty outcome inversion (QT)**: on clean outcomes (lab hERG, CredibleMeds clinical) structure/mechanism predict QT-risk & outrank popularity; on dirty TWOSIDES it inverts | QT is COMMON; clean labels partly structure/rule-derived (circular); contrast not fully controlled | Better as a **section** of flagship, not standalone |
| F7 | **On a clean outcome, rare DDIs are structure-predictable** (DrugBank rare_only 0.106 vs 0.0001 floor) | random-negative inflation + circular labels | Side observation only |

## C. HONESTY LEDGER — WITHDRAWN (do NOT cite)

- 6.12/6.13 "rep > structure on rare": full-data rep is label-leaky for cold drugs; train-only degree degenerate in cold split. WITHDRAWN.
- 5-seed positives that died at 10 seeds: 6.16 aux (+0.011), 6.18 target (+0.016). WITHDRAWN.
- "839×, rare detectable, intuition vindicated" framing: random-negative + circular-label confounds. WITHDRAWN.

## D. Honest paper count

**These are mostly ONE connected story, not many papers.** F1–F5 all support a single thesis:
*spontaneous-report DDI evaluation is popularity-confounded, and common→rare knowledge transfer does not
improve rare/serious-rare detection under strict cold.*

- **1 FLAGSHIP paper (strong, honest, publishable):** benchmark (F1) + confound diagnosis (F2) +
  chemistry-at-floor (F3) + the rigorous multi-method transfer negative (F4) + structure→mechanism (F5)
  as mechanism. A rigorous negative-result + benchmark paper (valued at reproducibility/PV venues).
- **Optional spinoff 1 (weaker, hedged):** the clean-vs-dirty outcome demonstration (F6/F7) — better
  folded into the flagship as a section than published alone (circularity caveat).
- **Optional spinoff 2 (resource):** the strict-cold split as a standalone reusable benchmark/dataset
  descriptor (F1 packaged as a resource).

**Bottom line: 1 solid flagship; up to 2 weaker spinoffs that are better as sections/resource. Not 4–5
separate papers.** Connected work, one coherent contribution.
