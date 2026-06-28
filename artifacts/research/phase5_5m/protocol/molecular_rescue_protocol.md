# Molecular Rescue Protocol (Phase 5.5M-B) — PREDECLARED

> Provenance 2026-06-28 · commit 592db06 · scripts/phase5_5m_protocol.py. Written BEFORE any rescue
> model. **No post-hoc tuning on the Phase-5 12 test splits; no selection on the final holdout.**

## Option B — fresh strict drug-disjoint cold splits (seeds not used in Phase 5)
- **Development (selection):** seeds [7, 77, 777] — all architecture/feature/hyperparameter choices here.
- **Final holdout (claim, run ONCE):** seeds [2024, 4096, 8192] — never used for selection.
- Ratio/mode: A_70_15_15 / label_blind_random (random; product-stratified reserved as conservative anchor if needed).

## Paired-comparison rule (carry from Phase 5)
On the FINAL holdout, M3 (ASL) and M9 are **re-run on the same fresh splits** — rescue numbers are
compared to M3/M9 on the SAME split_id (apples-to-apples paired CI), never to Phase-5 split numbers.

## Win condition (predeclared; see molecular_claim_verdict.csv)
A rescue model supports the original claim only if it beats ASL serious-rare on the FINAL holdout with
paired CI excluding 0, beats M9, improves more than 1-2 labels (helped/hurt), is explainable via
molecular anchors, and does not destroy common. **A clean negative after honestly attempting MB1+MB2
is a complete, valid result (verdict C).** No escalation/fishing through MB3-MB6 for a positive.

## Feasibility of the fresh splits
                           split_id  role  seed  train_pairs  test_pairs  drug_overlap_train_test  serious_rare_test_evaluable  gate_pass
   A_70_15_15|label_blind_random|s7   dev     7       108240        3555                        0                           86       True
  A_70_15_15|label_blind_random|s77   dev    77        99162        5299                        0                          614       True
 A_70_15_15|label_blind_random|s777   dev   777        99209        5291                        0                          315       True
A_70_15_15|label_blind_random|s2024 final  2024        96052        7309                        0                          488       True
A_70_15_15|label_blind_random|s4096 final  4096       101877        5468                        0                          308       True
A_70_15_15|label_blind_random|s8192 final  8192       103930        5187                        0                          385       True
