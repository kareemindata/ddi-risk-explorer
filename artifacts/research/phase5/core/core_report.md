# Core Model Report (Phase 5C) — REFERENCE SPLIT ONLY (no claims)

> Provenance: 2026-06-26 · harness `scripts/phase5_strict_train.py --mode reference --epochs 25` ·
> reference strict split A_70_15_15/random/s123, single seed. Results:
> `core_results_reference_split.csv` (schema-validated, 139 rows). bias-leak guard:
> `bias_leak_guard.json` (M8, M9 = PASS). **SINGLE SPLIT — these are NOT claims. The reference split
> is the easy, high-coverage end (Phase-3.5 degree confound r=0.91). The headline is the repeated
> 12-split mean±CI (running). Observed-signal ranking, not clinical outcome.**

## Reference-split metrics (macro-AP unless noted)

| model | serious_rare | common | macro | micro | P@15 | R@15 |
|---|---:|---:|---:|---:|---:|---:|
| M0 random | 0.00248 | 0.0551 | 0.0291 | 0.0272 | 0.019 | 0.001 |
| M1 prevalence (= no-skill floor) | 0.00056 | 0.0532 | — | — | — | — |
| M2 train-only popularity | 0.00056 | 0.0532 | 0.0272 | 0.0272 | 0.007 | 0.000 |
| **M3 ASL** | 0.00501 | 0.0676 | 0.0371 | **0.3208** | **0.6887** | 0.1377 |
| M6 ASL no-ID | 0.00228 | 0.0641 | 0.0338 | 0.3124 | 0.6852 | 0.1365 |
| M7 ASL OOV-ID | 0.00502 | 0.0705 | 0.0387 | 0.3224 | 0.6834 | 0.1346 |
| M8 transfer-stratified | 0.00179 | 0.0584 | 0.0306 | 0.2677 | 0.6908 | 0.1390 |
| M9 progressive-transfer | 0.00193 | 0.0588 | 0.0309 | 0.2668 | 0.6903 | 0.1389 |

## Reference-level observations (NOT claims — single split, await 12-split CI)

1. **Deep models clearly learn the FREQUENT signal.** micro-AP 0.27–0.32 and P@15 ≈ 0.69 for all deep
   models vs ≈ 0.027 / ≈ 0.01 for baselines — a large, unambiguous gap on common/frequent retrieval.
2. **On SERIOUS-RARE, every model is in the noise.** Deep serious-rare macro-AP 0.0018–0.0050 sits
   around the **random** baseline (0.0025) and just above the **floor** (0.0006). Differences at this
   scale are within single-split, few-positive-label noise.
3. **Transfer/progressive (M8/M9) do NOT beat the single-head ASL (M3) here** — on serious_rare,
   common, macro, AND micro, M3 ≥ M8 ≈ M9 on this split. (Contrast the semi-cold past where 3B beat
   ASL on common — strict cold does not reproduce that on the reference.)
4. **ID-ablation (see `id_ablation/`):** full-ID ≈ OOV-ID; no-ID marginally lower — no test-identity
   exploitation.
5. **bias-leak guard PASS** for M8/M9 (tail final-classifier bias not copied from common).

## What this means for the claim gate (provisional, pending repeated)
- Likely **SUPPORTED** after CI: claim 10 (models remain at serious-rare noise floor under strict
  cold); claims 2/4 only on the **micro/common** views, NOT serious-rare macro.
- Likely **NOT SUPPORTED**: claim 6 (M9 improves serious-rare) and even claim 7 (M9 improves
  common/macro) — M3 single-head leads on this split.
- All deferred to the **repeated 12-split paired CI**. No claim is made from this single (easy) split.
