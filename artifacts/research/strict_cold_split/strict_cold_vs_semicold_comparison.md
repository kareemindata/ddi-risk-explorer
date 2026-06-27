# Strict Cold vs Semi-Cold vs Old Both-Unseen Subset vs Warm Benchmark (Phase 3.5)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer. Compares four
> evaluation regimes. **No model performance is reported here** — these are split/denominator
> properties only.

## The four regimes

| property | OLD semi-cold (primary→secondary) | OLD both-unseen subset | **NEW strict cold (primary)** | warm Decagon-style |
|---|---|---|---|---|
| drug-disjoint train/test? | **No** (overlap 1,217) | n/a (carved) | **Yes (0)** | No (transductive) |
| pair-disjoint? | yes (0) | yes | yes (0) | no (transductive) |
| test definition | ≥1 unseen drug per pair | both-unseen carved from semi-cold test | both drugs unseen, purpose-built | frequent labels, balanced 1:1 |
| test pairs | 54,040 | **3,906** | **4,439** (reference; 12 splits 4,316–6,278) | per-label balanced |
| valid drug-disjoint? | No (~86% seen) | n/a | **Yes** | n/a |
| label set | full 12,725 (semi-cold bands) | full | full 12,725 (strict bands) | top-964 / freq≥500 frequent |
| serious_rare evaluable | 771 (semi-cold bands) | (subset of 771) | 478 (reference; 137–478 across splits) | 0 (frequent only) |
| role | **secondary** operational benchmark | retired (superseded) | **primary** stress-test benchmark | sanity vs the field |

## ⚠️ Numbers are NOT directly comparable across regimes

- **478 (strict) ≠ 771 (semi-cold).** They use **different bands** (strict train_freq is computed on a
  smaller 107k-pair train ⇒ labels shift band ⇒ a different `serious_rare` set) AND a different,
  smaller test set. Likewise **strict serious_rare_trainable 1,135 ≠ Phase-2 1,098**. These are
  different label populations; comparing the raw integers is a category error (see
  `strict_cold_denominator_report.md`).
- **771 (serious-rare test-evaluable) ≠ 964 (Decagon).** Carried from Phase 2.5: disjoint by
  construction; serious-rare is the rare/extreme tail, Decagon is the frequent head.

## What changes (and two genuine wins)

1. **Strict cold replaces semi-cold as the primary cold claim.** The old "cold-drug / unseen-drugs"
   label (overlap 1,217; 92.8% of test pairs had a *seen* partner) overstated inductiveness.
2. **WIN — strict valid is now drug-disjoint**, repairing the Phase-3 finding that early stopping ran
   on an ~86%-seen valid set (model-selection distribution mismatch). Strict fixes it.
3. **WIN — strict gives 4,439 purpose-built both-unseen test pairs vs only 3,906** in the old carved
   subset: the dedicated partition is **better-powered** for genuine inductive evaluation than slicing
   the semi-cold test.

## What old (semi-cold) results can still be used for

- As a **secondary, operational** benchmark (the realistic deployment mix where one drug is often
  already known), clearly relabelled **"≥1-unseen-drug inductive"** (Phase-3 F8), never "drug-disjoint".
- The semi-cold multi-seed result remains a valid *transitional* number, but the **headline cold
  contribution moves to the strict drug-disjoint repeated benchmark**.

## What old claims are now forbidden

"drug-disjoint cold split" / "fully cold" / "both-drugs-unseen generalization" applied to the **old**
semi-cold split. Those claims are only earned by the strict split, and only with multi-split CIs.
