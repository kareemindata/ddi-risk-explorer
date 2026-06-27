# Split Integrity & Leakage Report — Phase 3 / Gate A

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit fa2b35a
> · script `scripts/phase3_split_audit.py` · computed from `rq5_full_pairs_dataset.csv`. No training.

## Results

| metric | value | pass condition | status |
|---|---:|---|:--:|
| train_drugs | 1,424 |  |  |
| valid_drugs | 1,408 |  |  |
| test_drugs | 1,677 |  |  |
| heldout_drugs_test_only | 292 | truly unseen |  |
| drug_overlap_train_test | 1,217 | == 0 (strict cold) | FAIL |
| drug_overlap_train_valid | 1,208 |  |  |
| drug_overlap_valid_test | 1,317 |  |  |
| test_pairs_total | 54,040 |  |  |
| test_pairs_both_unseen | 3,906 | strict-cold subset |  |
| test_pairs_one_unseen | 50,134 | semi-cold (1 seen partner) |  |
| test_pairs_zero_unseen | 0 | must be 0 for inductive | PASS |
| canonical_pair_overlap_train_test | 0 | == 0 | PASS |
| canonical_pair_overlap_train_valid | 0 | == 0 | PASS |
| canonical_pair_overlap_valid_test | 0 | == 0 | PASS |
| reversed_pair_overlap_train_test | 0 | == 0 | PASS |
| duplicate_pair_id_rows | 0 | == 0 | PASS |
| duplicate_canonical_pairs | 0 | == 0 | PASS |
| self_pairs_ID1_eq_ID2 | 0 | == 0 | PASS |

## Verdict on Gate A

- **Pair level: PASS.** Canonical (unordered) train/test pair overlap = **0**, reversed-pair
  overlap = **0**, no duplicate `pair_id`s, no duplicate canonical pairs, no self-pairs. **No test
  PAIR was seen in training.**
- **Drug level: the strict condition (train/test drug overlap == 0) is NOT met** — overlap =
  **1,217**. The split is a **">=1-unseen-drug" inductive split**, not a
  strictly both-unseen one: every test pair has >=1 held-out drug
  (0 pairs have zero), but only **3,906**
  (7.2%) test pairs are strictly both-unseen;
  **50,134** (92.8%)
  pair one **unseen** drug with a **seen** one. Truly held-out drugs = **292**.

**Implication (optimism, not classic leakage).** No test pair/label was memorised, but in 92.8% of
test pairs the **seen partner drug's RxNorm-ID embedding is trained**, so the cold score is
**optimistic relative to a strict both-unseen split**. This must be DISCLOSED and the split labelled
">=1-unseen-drug inductive", not "drug-disjoint". See `rxnorm_id_leakage_report.md` for the required
strict-subset re-evaluation and OOV/no-ID ablations (Phase 5, config-only here).

**Gate A status: NEEDS WORK** — pair-disjoint and reproducible, but not drug-disjoint; the
cold-generalization claim is gated on the strict both-unseen subset + ID ablations.
