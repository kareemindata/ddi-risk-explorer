# serious_rare 771 Construction Trace

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 1616634 · script `scripts/phase2_5_771_decagon.py` · proven from code+data.

**Original producer:** `scripts/run_rq5_fulldata_experiments.py` (lines 157-170).
```
n_test_pos = Yte.sum(0)
sr = (severity in {serious, severe, fatal}) AND (band in {rare, extreme})   # line 158
serious_rare_evaluated = sum( (AP not NaN) AND sr )                              # line 170  -> 771
```
**Committed artifact:** `rq5_full_label_coverage.csv` -> "Serious-Rare Evaluated Labels" = **771**
(arms B/C/E/F/G/H), 724 (D, graph-only), **0** (A, threshold-delete).

| property | value |
|---|---|
| label universe | full no-drop 12,725 (modeled), evaluated subset |
| frequency band rule | band in {rare, extreme} (train_freq 1-49) |
| severity rule | severity in {serious, severe, fatal} (keyword heuristic) |
| trainable restriction | implicit (rare/extreme => train_freq>=1) |
| test-positive restriction | yes (AP defined => n_test_pos>0) |
| absent excluded? | **YES** — band in {rare,extreme} only; the 97 absent-serious are counted
  **separately** as `n_absent_serious` (line 228) and reported as a split limitation (line 309) |
| old 4-stratum involved? | **NO.** `label_layers.py` serious_rare=1,195 (includes absent) is a
  *different, broader* definition used only by `label_layer_summary.json`; it is NOT 771's lineage |
| Decagon/benchmark code involved? | **NONE** |
| canonical reproduction | `layers/layer_index.csv` `is_serious_rare_test_evaluable` = **771** (same rule) |

Label IDs committed in `serious_rare_771_labelset.csv`.
