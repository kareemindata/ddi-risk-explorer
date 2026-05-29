# Long-Tailed DDI — RQ2/RQ3 Evidence (real TWOSIDES)

> Every section below is generated from computed results. An RQ with no evidence is rejected by `RQAnswer.validate()`.

### RQ2 — Is frequency thresholding legitimate for sensitive healthcare data?

**Hypothesis.** Raw-frequency thresholding inflates headline metrics while deleting the clinically important tail; it is legitimate only as a documented sensitivity analysis.

**Experiment.** scripts/run_research_rq2_rq3.py -> rq2_threshold_sweep over grid (1, 5, 10, 25, 50, 100, 200) on 12,726 labels / 42.9M rows

**Metrics.** labels_removed, pct_label_space_removed, pct_positive_rows_retained, pct_serious_removed

**Key results.**
  - threshold_200_labels_removed: 7413
  - threshold_200_pct_label_space_removed: 58.25
  - threshold_200_pct_positive_rows_retained: 99.3503
  - threshold_200_pct_serious_removed: 58.49
  - threshold_200_serious_labels_removed: 1457

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq2_threshold_sweep.csv`

**Answer (evidence-based).** A >=200 frequency cut deletes 7,413 of 12,726 labels (58.25% of the label space) while retaining 99.3503% of positive rows. It removes 1,457 serious/severe/fatal side effects (58.49% of all serious labels). Because the cut barely touches the row count but erases most of the label space, it inflates aggregate row-weighted metrics while hiding tail failure. Thresholding is legitimate ONLY as a documented sensitivity analysis, not a silent default.

**Limitations.** Severity is a keyword heuristic; an expert MedDRA-IME map would sharpen the serious-label counts.

**Next step.** RQ6: replace the cut with disproportionality (PRR/IC025), which the data already carries (A/B/C/D/PRR columns).


---

### RQ3 — Should rare side effects be called 'outliers'?

**Hypothesis.** The rare tail contains real serious ADRs (cancer, organ failure, fatal events), so 'outlier' mislabels a clinical safety decision as data cleaning.

**Experiment.** scripts/run_research_rq2_rq3.py -> rq3_severity_of_tail: severity x band crosstab + serious-rare enumeration

**Metrics.** n_serious_in_tail, frac_tail_serious

**Key results.**
  - rare_extreme_tail_labels: 5424
  - serious_in_tail: 1071
  - frac_tail_serious: 0.1975

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq3_severity_by_band.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq3_serious_rare_examples.csv`

**Answer (evidence-based).** The rare+extreme tail holds 5,424 side effects, of which 1,071 (19.7%) are serious/severe/fatal real conditions (e.g. organ failure, oncologic and cardiac events). These are low-FREQUENCY, not low-IMPORTANCE; calling them 'outliers' mislabels a clinical-safety decision as data cleaning. 'Rare event' is the correct framing, 'outlier' is not.

**Limitations.** Keyword severity may both over- and under-call specific PTs; directionally robust but not a substitute for clinical coding.

**Next step.** RQ7: severity-weighted evaluation so a missed serious-rare ADR costs more than a missed common nuisance SE.


---
