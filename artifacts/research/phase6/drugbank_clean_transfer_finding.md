# Phase 6.14-6.15 — CLEAN common->rare transfer test on DrugBank (the resolution)

> DrugBank adjudicated DDIs (data/drugbank.tab): 191,808 interactions, 86 mechanism-typed relations,
> common (60k pairs) -> rare (<10 pairs), self-contained drug structure (no TWOSIDES leakage). Outcome is
> CURATED, not reporting-biased. Drug-disjoint COLD split, 5 seeds, bootstrap CIs. Raw:
> `drugbank_transfer.json`, `drugbank_correct_transfer.json`. Provenance 2026-06-30.

## Two clean results

### A. POSITIVE (vindicates the core intuition): rare DDIs ARE detectable on a clean outcome
| | rare-type macro-AP (cold) |
|---|---:|
| rare_only (structure, trained on rare types) | **0.106** [0.094, 0.123] |
| random / prevalence floor | **0.0001** |
| => structure predicts rare DDIs at | **~839x the floor** |

On a clean adjudicated outcome, raw structure predicts even the rarest DDI types far above chance.
**Contrast with TWOSIDES**, where structure was AT the random floor on the rare end (Phase 6.12: 0.0019
vs 0.0015). => the reporting-biased OUTCOME (`O != Y*`) was the blocker hiding rare detectability -- not
an inherent un-learnability of rare signals. This is the user's core intuition, confirmed cleanly.

### B. NEGATIVE (the specific mechanism): common->rare TRANSFER does not help, tested 4 ways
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

## Honest verdict on the canonical claim
The claim has two separable parts; the data splits them cleanly:
1. **"Rare serious signals are detectable / the blocker is solvable"** -> **SUPPORTED.** On a clean
   outcome rare DDIs are ~839x-floor predictable from structure; the reporting-biased TWOSIDES outcome
   was the blocker. The user's instinct that rare detection is achievable is vindicated.
2. **"...by TRANSFERRING knowledge from common to rare signals"** -> **NOT SUPPORTED**, even on a clean
   outcome, even done correctly. The lever is the CLEAN OUTCOME + direct structural learning of rare
   types, NOT common->rare transfer. Four transfer recipes fail to beat the no-transfer baseline.

## Why this is a strong, publishable resolution (not a failure)
- It pins the mechanism: rare-DDI detectability is gated by OUTCOME quality (adjudicated vs spontaneous
  report), not by transfer methodology. A strict-cold benchmark + clean-vs-dirty outcome contrast +
  a falsified transfer mechanism is a complete, honest scientific story.
- Actionable: to detect rare serious DDIs, invest in CLEAN adjudicated outcomes (DrugBank/curated), not
  in transfer architectures. Direct structural learning on a clean rare-label set already works.
