# Phase 6.14-6.15 — CLEAN common->rare transfer test on DrugBank (the resolution)

> DrugBank adjudicated DDIs (data/drugbank.tab): 191,808 interactions, 86 mechanism-typed relations,
> common (60k pairs) -> rare (<10 pairs), self-contained drug structure (no TWOSIDES leakage). Outcome is
> CURATED, not reporting-biased. Drug-disjoint COLD split, 5 seeds, bootstrap CIs. Raw:
> `drugbank_transfer.json`, `drugbank_correct_transfer.json`. Provenance 2026-06-30.

## The solid headline (Result B); a heavily-hedged side observation (A)

### B. SOLID NEGATIVE (the specific mechanism): common->rare TRANSFER does not help, tested 4 ways
This is the robust, internally-controlled result: same dataset, same outcome, same cold eval -- ONLY the
training regime varies, so it is immune to the popularity / negative-sampling / label confounds. It also
agrees with the leak-free repeated_strict (M8/M9 transfer architectures do not beat the M3 base). It is
the honest answer to the user's specific claim.
DELTA = (transfer recipe rare-AP) - (rare_only rare-AP), 5 seeds, on the clean outcome:
| transfer recipe | rare-AP | DELTA vs rare_only | verdict |
|---|---:|---:|---|
| pretrain on common -> fine-tune on rare (principled) | 0.102 | **-0.003 [-0.012,+0.005]** | includes_0 (no help) |
| naive joint (common+rare) | 0.090 | -0.023 [-0.044,-0.004] | HURTS |
| joint, rare up-weighted 8x | 0.087 | -0.019 [-0.033,-0.006] | HURTS |
| frozen common encoder -> rare probe | 0.038 | (0.106 - 0.038) | far WORSE |

No recipe -- including the standard transfer-learning recipe (pretrain->finetune) -- beats learning the
rare types DIRECTLY. The best transfer recipe is statistically indistinguishable from (and slightly below)
rare_only. Rare DDI types carry their own structure-predictable signal; common-type knowledge does not
transfer to improve them, and naive sharing actively hurts (common types dominate the shared encoder).

### A. A SIDE OBSERVATION -- heavily hedged, NOT a vindication (do not lead with this)
rare_only reaches macro-AP 0.106 vs a 0.0001 prevalence floor. This is NOT clean evidence that true rare
clinical risk is detectable, for three reasons:
1. **Random-negative inflation**: the eval is positives + 2x *randomly sampled* non-pairs, so a high AP
   mostly measures "separate known drug-pairs from random drug pairs" -- far easier than ranking
   realistic candidates.
2. **Circular labels**: DrugBank typed interactions (e.g. "Drug1 may increase the QTc-prolonging activity
   of Drug2") are RULE-GENERATED from mechanistic/structural properties, so "structure predicts the
   DrugBank type" is partly definitional -- the same circularity trap as 6.11 (Z_clean = both-KR/PR).
3. **Uncontrolled contrast**: "structure at floor on TWOSIDES vs 0.106 on DrugBank" changed the outcome,
   the negatives, the task framing, AND the drug universe simultaneously -- a multi-variable comparison,
   not evidence that "outcome quality was the blocker."
=> Honest statement: a model trained directly on rare types learns them above its own (random-negative)
floor; this does NOT establish that true rare clinical risk is detectable, nor that outcome quality alone
explains the TWOSIDES result.

## Honest verdict on the canonical claim
1. **"...by TRANSFERRING knowledge from common to rare signals"** -> **NOT SUPPORTED** -- across dirty
   (TWOSIDES) and clean (DrugBank) outcomes, naive through correct recipes. This is the solid result.
2. **"Rare serious *clinical* risk is detectable"** -> **NOT ESTABLISHED** here (Result A is confounded by
   random negatives + circular labels). Genuinely testing it needs truly adjudicated rare *clinical*
   outcomes -- the open data path already surfaced to the user.

## The real, defensible contributions (honest, publishable, not nihilism)
- A strict drug-disjoint cold benchmark.
- The demonstration that spontaneous-report DDI signal (TWOSIDES) is popularity-confounded.
- A clean negative on the common->rare transfer mechanism (internally controlled on DrugBank + leak-free
  repeated_strict).
