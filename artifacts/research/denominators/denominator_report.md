# Denominator Report — Phase 2

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 9133051
> · script `scripts/phase2_denominators.py` · every value computed from committed data.

## Named denominator table (centerpiece)

| denominator | value | meaning | source |
|---|---:|---|---|
| `raw_label_universe` | 12,725 | all MedDRA terms with a committed name | `data/twosides_se_name_map.json` |
| `reachable_label_universe` | 12,503 | labels with >=1 positive anywhere in the modeled pair set | `rq5_reachable_labels.csv` |
| `modeled_label_universe` | 12,725 | the model's full no-drop output dimension | `rq5_full_label_band_index.csv` |
| `absent_untrainable_label_count` | 457 | train_freq==0; kept SEPARATE from extreme (222 unreachable + 235 reachable-but-not-in-train) | `layers/layer_index.csv` |
| `train_evaluable_label_universe` | 12,268 | train_freq>0; == modeled - absent | `layers/layer_index.csv (== coverage Trainable B-H)` |
| `test_evaluable_label_universe` | 10,773 | labels with >=1 TEST positive (AP defined) | `layers/layer_index.csv (== coverage Evaluated B/C/E/F/G/H)` |
| `deleted_by_threshold_label_count` | 8,041 | labels a >=200 frequency cut removes | `layers/layer_index.csv (== coverage A Deleted-by-Threshold)` |
| `deleted_by_graph_only_label_count` | 259 | labels with a full train positive but 0 train positives among both-graph pairs | `layers/layer_index.csv` |
| `serious_rare_total` | 1,098 | frequency_band in {rare,extreme} AND serious/severe/fatal heuristic (absent EXCLUDED) | `layers/layer_index.csv` |
| `serious_rare_total_OLD` | 1,195 | old layer scheme: rare/extreme/ABSENT AND serious (folded absent in) | `rq5/label_layer_summary.json` |
| `serious_rare_trainable` | 1,098 | serious_rare AND train_freq>0 (== total; rare/extreme always >=1) | `layers/layer_index.csv` |
| `serious_rare_test_evaluable` | 771 | serious_rare AND test_freq>0 | `layers/layer_index.csv` |
| `raw_pair_count` | 211,989 | all candidate drug pairs among the 1,916 retained products (no-drop keeps non-graph) | `rq5_full_pairs_dataset.csv` |
| `modeled_pair_count` | 211,989 | == raw (no-drop) | `rq5_full_pairs_dataset.csv` |
| `train_pair_count` | 119,810 | cold-split train | `rq5_full_pairs_dataset.csv split` |
| `valid_pair_count` | 38,139 | cold-split valid (early stopping) | `rq5_full_pairs_dataset.csv split` |
| `test_pair_count` | 54,040 | cold-split test | `rq5_full_pairs_dataset.csv split` |
| `graph_encodable_pair_count` | 157,889 | both drugs have a valid molecular graph (== exclusion-ledger 'usable') | `rq5_full_pairs_dataset.csv has_graph1&2` |
| `non_graph_pair_count` | 54,100 | >=1 drug lacks a graph; KEPT by no-drop, DELETED by graph-only ablation | `rq5_full_pairs_dataset.csv` |

### Per-arm (these are NOT interchangeable with the universe counts above)

| arm | evaluated labels | serious-rare evaluated | pairs used |
|---|---:|---:|---:|
| A_threshold_delete | 4,684 | 0 | 173,850 |
| B_fulldata_id_name_cat | 10,773 | 771 | 173,850 |
| C_fulldata_hybrid | 10,773 | 771 | 173,850 |
| D_graph_only_ablation | 10,565 | 724 | 129,174 |
| E_fulldata_hybrid_asl | 10,773 | 771 | 173,850 |
| F_fulldata_hybrid_weighted_bce | 10,773 | 771 | 173,850 |
| G_fulldata_hybrid_focal | 10,773 | 771 | 173,850 |
| H_fulldata_hybrid_db | 10,773 | 771 | 173,850 |

## Why the famous numbers differ (the whole point)

- **12,725** `modeled_label_universe` — the model's output space (all nameable MedDRA terms).
- **12,503** `reachable_label_universe` — of those, the ones with >=1 positive anywhere
  (222 have zero positives anywhere = unreachable).
- **12,268** `train_evaluable_label_universe` — train_freq>0
  (= 12,725 - **457** absent_untrainable). Note **457 != 222**: 222 are unreachable (0 everywhere),
  the other 235 are reachable in valid/test but absent from TRAIN.
- **10,773** `test_evaluable_label_universe` — labels with a TEST positive, so AP is defined
  (full arms B/C/E/F/G/H). The 1,495 trainable-but-not-test-evaluable labels exist but their cold
  test AP is undefined.
- **8,041** `deleted_by_threshold_label_count` — a >=200 cut removes these (= 12,725 - 4,684 common);
  arm A then reports macro over only 4,684 labels and **0** serious-rare — an easier denominator.
- **1,195 vs 1,098** serious_rare — OLD 4-stratum (rare/extreme/**absent** ∧ serious) vs CANONICAL
  (rare/extreme ∧ serious, absent EXCLUDED). The **97**
  difference is exactly the absent-frequency serious labels.
- **771** `serious_rare_test_evaluable` — canonical serious_rare (rare/extreme, hence trainable)
  with a test positive. It matches the full-arm "Serious-Rare Evaluated" because **both are
  restricted to TRAINABLE serious_rare**: the 97 absent-serious labels (verified: **50 of them DO
  have test positives**) are untrainable (train_freq=0) and excluded from evaluation in both schemes
  — NOT because they lack test positives. Arm D (graph-only) drops it to 724; arm A reports **0**.

## Provenance reconciliations (previously-flagged 'mysteries', now resolved)

- **"Pairs Used 173,850"** = `train_pair_count` + `test_pair_count` = 119,810 +
  54,040 (valid held out for early stopping). Arm D's 129,174 = train+test on the
  157,889 both-graph subset.
- **graph-only deletes 54,100 pairs** (== exclusion-ledger
  'excluded >=1 drug unresolved'); the no-drop universe re-includes them. 259
  trainable labels become unlearnable in that ablation (occur only in non-graph pairs).
- **`rq5_associations.csv` is the both-graph ledger** (157,889 pairs / 34.66 M positives), NOT the
  full universe — see `layers/label_frequencies_crosscheck.json`. Full-universe `valid_freq` per
  label is therefore **not reproducible from committed artifacts** (OPEN ITEM for the Data squad).

## Acceptance criteria
- [x] every count has name + value + source + computation + evaluability
- [x] no "all labels" without defining raw / modeled / evaluated
- [x] differing denominators explained, not forced to match
- [ ] **OPEN**: full-universe per-label valid_freq not reproducible (no full ledger committed)
