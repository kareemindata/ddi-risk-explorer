# Loss — Phase 5 Minimum Experiments (Phase 4D)

> Provenance: 2026-06-26. The minimum experiment set Phase 5 must run (when deep training is
> authorized). Configs: `loss_sensitivity_configs.json`. **Not run here.** All on the strict-cold
> primary benchmark (repeated over the 12 gate-passing splits), with the Phase-4A metric schema.

| # | experiment | what it isolates | unobserved treatment | required metrics |
|---:|---|---|---|---|
| 1 | **ASL full-negative** (current default) | reference | FULL_NEGATIVE_ASYMMETRIC | per-band AP, serious-rare AP, vs floor + train-only popularity |
| 2 | **downweighted-unobserved** (w grid) | sensitivity to 0=negative | NEGATIVE_DOWNWEIGHTED | same + w sweep |
| 3 | **sampled-unobserved OR ranking** | PU/ranking alternative | SAMPLED_(UN)LABELLED | Recall@K, Precision@K, sr-restricted rank |
| 4 | **no-RxNorm-ID ablation** | non-identity generalization | (loss = ASL) | per-band AP (isolate id signal) |
| 5 | **OOV-ID ablation** (held-out → shared OOV) | consistent unseen-drug handling | (loss = ASL) | per-band AP |
| 6 | **strict reference smoke run** | wiring/debug | ASL | sanity only (not a headline) |
| 7 | **repeated strict-cold over all 12 splits** | the PRIMARY result | ASL | **mean ± CI**, paired vs baselines |
| 8 | **product-stratified conservative subset** | harder anchor | ASL | mean ± CI (separate) |
| 9 | **serious-rare restricted metrics** | clinical-tail | — | AP, Recall@K vs train-only popularity |
| 10 | **common/frequent metrics** | sanity | — | AP (must be well above floor) |

## Acceptance for Phase 5
- every run beats (or honestly fails) the **no-skill floor** AND, on serious-rare, the **train-only
  drug-popularity** baseline — with mean±CI across the 12 splits;
- every metric row carries the Phase-4A schema fields;
- no run labels unobserved entries true negatives; no run reports scores as probabilities outside a
  calibration analysis;
- ID ablations (4, 5) are REQUIRED before any strict-cold generalization claim (Phase-3 gate).
