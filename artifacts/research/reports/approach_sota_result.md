# Approaching the tensor-SOTA — focused-model experiment (matched protocol)

All under the field protocol: top-964 (or freq≥500) frequent labels, balanced 1:1 negatives, transductive (warm). Mean ± std over 5 negative-sampling seeds.

| model | #labels | macro-AUROC | macro-AUPRC |
|---|---:|---:|---:|
| Decagon 2018 (published) | 964 | 0.872 | 0.832 |
| baseline: all-12,725 model on top-964 | 964 | 0.900 | 0.908 |
| **focused on top-964 (frozen)** | 964 | **0.903** | **0.9105** |
| **focused on top-964 + GINE fine-tune** | 964 | **0.9076** | **0.9142** |
| focused on freq≥500 (frozen) | 3472 | 0.9374 | 0.9392 |
| tensor-factorisation SOTA (published) | 963 | ~0.98 | ~0.97 |

*Honest reading: focusing capacity on the frequent labels (as the SOTA does) is the fair and strongest lever; encoder fine-tuning adds a little. Whether this closes the gap to ~0.97 is reported as-is, not promised.*