# Label-Set Overlap Report

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 1616634 · script `scripts/phase2_5_771_decagon.py` · proven from code+data.

Full pairwise matrix in `labelset_overlap_matrix.csv`. Key comparisons:

| comparison | |A| | |B| | A∩B | A only | B only | Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| 771_vs_decagon964 | 771 | 964 | 0 | 771 | 964 | 0.0 |
| 771_vs_decagon3472 | 771 | 3472 | 0 | 771 | 3472 | 0.0 |
| 771_vs_threshold200 | 771 | 4684 | 0 | 771 | 4684 | 0.0 |
| decagon964_vs_threshold200 | 964 | 4684 | 964 | 0 | 3720 | 0.205807 |
| decagon964_vs_common | 964 | 4684 | 964 | 0 | 3720 | 0.205807 |

**Interpretation.**
- **771 ∩ Decagon-964 = 0** and
  **771 ∩ Decagon-3472 = 0**: the serious-rare tail
  is **completely disjoint** from the benchmark label set (opposite ends of the frequency axis).
- **771 ∩ threshold-200 = 0**: by construction
  (rare/extreme = train_freq<50 vs frequent = train_freq>=200).
- **Decagon-964 ⊂ common** (964/964 inside): the
  benchmark uses the most frequent labels, a strict subset of the common band.
