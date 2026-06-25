# Fair head-to-head vs the field (same protocol)

Our full-data multi-modal ASL model trained on the WARM (transductive) split, then scored under the field's exact evaluation protocol (frequent labels + balanced 1:1 negatives), so the AUROC/AUPRC are directly comparable.

| protocol | #labels | macro-AUROC | macro-AUPRC | micro-AUROC | micro-AUPRC |
|---|---:|---:|---:|---:|---:|
| Decagon 2018 (published) | 964 | 0.872 | 0.832 | — | — |
| tensor-SOTA (published) | 963 | ~0.98 | ~0.97 | — | — |
| **Ours — Decagon-style (≥500)** | 3472 | **0.941±0.000** | **0.942±0.000** | 0.859 | 0.868 |
| **Ours — Decagon-matched (top-964)** | 964 | **0.900±0.000** | **0.908±0.000** | 0.858 | 0.871 |

*(For reference, our DEFAULT protocol — all 12,725 labels, full natural imbalance (base rate 0.0159) — gives micro-AUROC 0.988 / micro-AP 0.697; that AP is NOT comparable to the balanced numbers above.)*

**Reading:** under the field's own balanced/frequent-label protocol, these macro-AUROC / macro-AUPRC numbers ARE directly comparable to Decagon (0.872 / 0.832) and the tensor SOTA (~0.97 / ~0.97). Compare honestly, layer the caveats (we still also do the full tail + the inductive cold split they do not).