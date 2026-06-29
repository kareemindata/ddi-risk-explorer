# Phase 6.4/6.5 — auxiliary mechanism supervision: mechanism-specificity CONFIRMED, net gain split-dependent

> Real training (no frozen probe). "Transfer KNOWLEDGE not labels": the model is trained to ALSO
> predict CYP inhibition (TDC, 518 labeled drugs) as an auxiliary task on the drug representation,
> alongside the main side-effect ASL loss. Strict drug-disjoint cold, 12 gate-passing splits, paired.
> Arms: plain (λ=0) | cyp_aux (real CYP) | random_aux (shuffled CYP = same task, no real mechanism).
> Raw: `aux_validation.json`. Provenance 2026-06-29.

## Serious-rare, paired over 12 strict splits
| comparison | mean Δ | 95% CI | verdict |
|---|---:|---|---|
| **cyp_aux − random_aux** (mechanism-specificity) | **+0.00120** | **[+0.0003, +0.0021]** | **EXCLUDES 0 — positive** |
| cyp_aux − plain (net benefit) | +0.00061 | [−0.0003, +0.0015] | UNRESOLVED |
| random_aux − plain (pure regularization) | −0.00059 | [−0.0013, +0.0002] | UNRESOLVED (slightly negative) |

means: cyp_aux **0.00355** > plain 0.00294 > random_aux 0.00235.

## Split-type breakdown (the key nuance)
| split type | cyp_aux − plain (serious-rare) | n |
|---|---:|---|
| **random** (easier, high-coverage) | **+0.00158 (all 6 positive)** | 6 |
| **product-stratified** (conservative anchor) | −0.00037 (mixed) | 6 |

## Reading (facts vs interpretation)
- **FACT — mechanism content specifically helps.** Learning REAL CYP beats learning RANDOM labels with
  a paired CI excluding 0 (+0.0012). This is the **strongest evidence so far FOR the hypothesis**:
  it is the *mechanism*, not the auxiliary task per se, that improves serious-rare. (random_aux even
  slightly *hurts* vs plain → a random aux task is not helpful; the CYP content is what matters.)
- **FACT — net gain over plain is NOT robust.** cyp_aux beats plain on all 6 random splits (+0.0016)
  but not on the 6 product-stratified splits (−0.0004) → overall UNRESOLVED. So CYP alone (518 drugs)
  is **not enough** for a robust improvement.
- **Magnitude honesty.** Even cyp_aux serious-rare ≈ 0.0036 — still tiny absolute (near floor); this is
  a *relative*, mechanism-specific signal, not clinically-useful detection.

## Implication / next
The **direction is validated**: a model that *learns mechanism* does measurably better than one that
learns noise. The limiter is mechanism **coverage/breadth** (CYP = one PK axis, 518 drugs). → Phase 6.6
tests **drug→TARGET (PD)** auxiliary supervision (DGIdb, 1,218 drugs, 60 genes incl. AR/DRD2/EGFR/
ABCB1/HRH1) — broader mechanism + 2.4× coverage — to see if the net-over-plain becomes robust across
both split types. This is the first genuinely positive, mechanism-specific transfer signal in the
project, reported with its honest split-type caveat.
