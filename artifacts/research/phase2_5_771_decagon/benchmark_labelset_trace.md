# Benchmark (Decagon-style) Label-Set Trace

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 1616634 · script `scripts/phase2_5_771_decagon.py` · proven from code+data.

**Script:** `scripts/run_benchmark_protocol.py` (also `scripts/approach_sota.py`).
**Functions:** `main()`, `multi_seed(cols)`, `balanced_eval(P, Y, cols, rng, min_pos=10)`.

| property | value (from code) |
|---|---|
| frequency source | `tf = band_index["train_freq"]` (line 68) — **TRAIN** frequency |
| matched rule | `top964 = np.argsort(-tf)[:964]` (line 118) — the 964 **most frequent** labels |
| style rule | `freq_cols = np.where(tf >= 500)[0]` (line 117) → **3,472** labels |
| final label count | **964** (matched) / **3,472** (freq>=500) |
| split | `make_splits(cold, "warm")`; scored on **warm/transductive** test |
| negative sampling | **balanced 1:1** (`n = min(len(pos), len(neg_all))`, line 44) |
| label IDs | committed in `benchmark_labelset.csv` (the 964 set) |
| published targets | Decagon 2018 = 964 labels (0.872/0.832); tensor-SOTA = 963 (~0.97) |
| our committed result | `artifacts/research/reports/benchmark_protocol_result.json` (matched 0.900/0.908) |

The benchmark labels are the **top of the frequency distribution**; verified subset of the common
band (964 / 964 inside common; 0 outside).
