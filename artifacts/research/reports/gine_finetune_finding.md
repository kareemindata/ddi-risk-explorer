# True GINE Encoder Fine-Tuning — Finding

**The biggest untested lever, run end-to-end. Verdict: it confirms the ceiling.**

Arm E only made the *frozen* graph vectors trainable. This experiment
(`scripts/run_gine_finetune.py`) unfreezes the pretrained **GINE encoder itself** and
re-encodes all 1,499 drug molecular graphs (37,898 atoms) **live every training step**
(encoder LR 2e-4), feeding the layered F heads (per-layer ASL + transfer). Controlled
**frozen-vs-finetune** comparison, both splits, **3 seeds** each (12 runs).

## Result (micro-AP, mean over 3 seeds)

| split | layer | frozen | fine-tuned | Δ |
|---|---|---:|---:|---:|
| cold | common | 0.3082 | 0.3246 | **+0.0164** |
| cold | mid | 0.00153 | 0.00138 | −0.00015 |
| cold | rare | 0.000197 | 0.000164 | −0.00003 |
| cold | **serious_rare** | 0.000174 | 0.000155 | **−0.00002** |
| warm | common | 0.7047 | 0.7094 | +0.0048 |
| warm | mid | 0.1194 | 0.1267 | **+0.0073** |
| warm | rare | 0.0351 | 0.0391 | +0.0040 |
| warm | **serious_rare** | 0.0470 | 0.0486 | +0.0015 |

## Reading

- **Cold tail: zero movement (even marginally negative, within noise).** Unfreezing and
  retraining the entire graph network does **nothing** for rare/serious_rare on *unseen* drugs.
  This is the strongest possible evidence that the cold-tail gap is a **data/information ceiling**
  (hundreds of zero-positive labels for unseen drugs), **not** encoder capacity.
- **Warm: small, consistent, real gains.** Every warm layer improves (mid +0.007 and rare +0.004
  are the clearest; serious_rare +0.0015 is marginal, ≈ noise). A genuine but modest improvement on
  *seen* drugs.
- **Target still unreachable.** Warm serious_rare 0.047 → 0.049 — an ~811× lift over random but ≈0.05
  absolute, nowhere near 0.96. The most powerful lever in the toolbox confirms 0.80 cold / 0.96 warm
  is not attainable by honest modeling.

## Conclusion for the thesis / paper

The honest levers are now exhausted from every direction — a 36-run layered sweep, an overfit proof,
a leakage-free preflight, and true encoder fine-tuning. The clinically critical **serious-rare tail
cannot be predicted to high AP on unseen drugs because the information is not in the data**, not
because of any implementation, metric, or effort gap. The defensible, publishable contribution is the
**method + the honest characterization of exactly where and why the tail collapses** — plus a modest,
real fine-tuning gain on seen drugs — never a forced 0.80/0.96. (Artifacts: `gine_finetune_summary.csv`,
`gine_finetune_raw.csv`, `gine_*_seed*.json`.)
