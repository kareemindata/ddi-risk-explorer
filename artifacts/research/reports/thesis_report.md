# Long-Tailed DDI Side-Effect Prediction — Evidence Report

> Every section below is generated from computed results. An RQ with no evidence is rejected by `RQAnswer.validate()`.

### RQ1 — Is the dataset complete, version-pinned, auditable, and clinically interpretable?

**Hypothesis.** The current PyTDC TwoSides cache is degenerate and non-auditable, so it must be replaced before modeling.

**Experiment.** scripts/run_research_phase0.py -> phase0_data_gate.run_phase0

**Metrics.** n_rows, n_unique_side_effects, max_label_freq, unnamed_fraction, name_map_coverage

**Key results.**
  - verdict: UNFIT
  - halted: True

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\reports\phase0_data_card.json`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\phase0_checks.csv`

**Answer (evidence-based).** The configured TwoSides source is NOT fit for long-tail research. The pipeline halted at Phase 0 by design — see remediation in the data card.

**Limitations.** Cannot evaluate any downstream RQ until a version-pinned, named, non-degenerate release is supplied.

**Next step.** Source Tatonetti/Stanford TWOSIDES or OnSIDES with a persisted CUI->MedDRA map; re-run this gate.


---
