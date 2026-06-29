# Phase 6.11 — Clean vs dirty QT outcome at the pair level: confirms the popularity confound (NOT transfer)

> Same 60,000 small-molecule drug pairs, same two predictors, TWO outcomes. Held-out scaffold-disjoint,
> **both drugs unseen** (strict cold). Clean = both drugs CredibleMeds Known/Possible Risk (840 pos).
> Dirty = >=1 TWOSIDES QT co-report (17,949 pos). Raw: `clean_ddi_benchmark.json`. Provenance 2026-06-29.

## Result
| predictor | → CLEAN (CredibleMeds both KR/PR) | → DIRTY (TWOSIDES QT co-report) |
|---|---:|---:|
| structure (Tanimoto + descriptors) | **0.642** | 0.533 |
| degree / popularity | **0.474** | **0.830** |

CIs pending (paired bootstrap over folds; 840 clean positives → expect ~±0.05-0.10 on the clean column,
so 0.474 is "chance", not a meaningful "below chance"). **Do not cite as a performance claim until CIs
are attached** (project rule).

## What this DOES show (the honest, narrow finding)
- In TWOSIDES, the QT **co-report** outcome is dominated by **reporting popularity** (degree 0.830),
  which **masks** structural signal (structure 0.533).
- **QT-prolongation itself is structure-predictable** — on a clean clinical proxy, structure beats
  popularity. So co-report-based DDI benchmarks are **popularity-confounded**, and clean outcomes are
  needed to see structural/mechanistic signal.

## What this does NOT show (correcting an earlier overclaim)
- **It is not a test of the user's claim.** The claim is COMMON→RARE *transfer* (knowledge built on
  common side-effect signals helps detect **rare/serious-rare** ones). This branch does none of that:
  1. **QT here is a COMMON signal, not rare** (8k-18k positive pairs). The rare-signal wall (1-2
     positives/label) is **untouched**.
  2. **The predictor that works is raw structure/QSAR, not transferred learned knowledge.** Across
     6.9/6.10 we found rep ≈ structure (rep→hERG 0.72 ≈ structure 0.79; rep→CredibleMeds 0.768 ≈
     structure 0.758). The fingerprints carry the QT signal with **no training at all** — that is the
     **opposite** of "the common-signal knowledge base is doing the work."
  3. **6.11 is drug-level QSAR in a pair costume.** Z_clean = (A is KR/PR) AND (B is KR/PR) — predicting
     each drug's QT-risk and conjoining. There is **no pair-interaction** signal in it, so this is not a
     "DDI-level proof."
- 6.9 / 6.10 / 6.11 are therefore **one fact** ("structure predicts QT-prolongation") measured three
  ways — not three independent confirmations.
- The clean/dirty "inversion" is **partly definitional** (Z_clean is a structure-determined conjunction;
  Z_dirty is a reporting-volume event), so it is evidence for the popularity confound, not for transfer.

## Status of the canonical claim
**Not yet tested.** This branch confirmed the popularity confound (real, publishable methodological
result) but did not test common→rare transfer.

## What WOULD test the claim (the pivot — not a wall)
A design with all three at once:
1. a **rare** signal (serious-rare labels, 1-2 train positives) — the actual subject of the claim;
2. a **clean** outcome (adjudicated, not co-report volume);
3. an **isolate-transfer** design: pit the trained representation against a **structure-only QSAR
   baseline**. If rep ≈ structure (as found so far), there is **no transferred knowledge to credit**;
   transfer is only demonstrated if rep **beats** structure on the rare+clean target.
Honest hard part: (1)+(2) together is scarce — clean adjudicated outcomes for **rare serious** events
barely exist. That scarcity is itself a finding worth stating.
