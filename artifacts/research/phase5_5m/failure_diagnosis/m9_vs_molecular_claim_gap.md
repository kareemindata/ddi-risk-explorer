# M9 vs the Molecular Claim — the gap (Phase 5.5M-A)

> Provenance 2026-06-28. Why the M9 negative does NOT falsify the original claim, and why molecular
> rescue is a valid distinct test.

## What M9 tested (and the result, kept visible)
Frequency-layer trunk transfer (common-head trunk → rarer heads). **Unsupported:** M9−M3 serious-rare
paired CI includes 0 (+0.00023 [−0.00059, +0.00104]); M9 is significantly **worse** than M3 on common
micro-AP (−0.063). M9 remains the **failed frequency-transfer baseline**.

## What M9 did NOT test
1. **Molecular/substructure-bridged transfer** — letting a serious-rare label borrow from common
   labels that share fingerprints / functional groups / bond patterns.
2. **Label-mechanism (organ-system) anchored transfer** — restricting transfer to medically related
   labels (e.g. a rare hepatic event borrowing from common hepatic events), not "all common → all rare".
3. **Pairwise molecular compatibility features** — Tanimoto similarity, descriptor differences,
   functional-group co-occurrence between the two drugs of a pair.

## The honest framing (advisor-anchored)
- **Marginal-value test, not molecular-vs-nonmolecular.** Plain ASL (M3) already consumes molecular
  structure via the frozen GINE embedding. So molecular rescue asks: *does explicit
  fingerprint/Tanimoto/anchor-bridging on top of already-present GINE beat ASL?*
- **The Phase-5 ceiling was label SPARSITY, not feature choice** (~7–8 of 478 serious-rare labels
  rank-able; ~1–2 train positives per serious-rare label). Molecular features cannot manufacture
  positives. So the honest prior is **C (unsupported) or D (inconclusive)**, and the one place a real
  effect could exist is **transfer bridging (MB2), not "more features" (MB1, which is closest to what
  ASL already does).**

## Why rescue is still the right next attempt
The original claim is specifically about transfer **grounded in molecular structure and medically
meaningful relationships**. M9 tested neither. MB1 (molecular pair features) and MB2 (molecular-anchor
transfer) test exactly that, under the same strict drug-disjoint cold benchmark, on fresh held-out
splits — so the claim gets a fair, honest test before any verdict.
