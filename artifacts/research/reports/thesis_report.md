# Long-Tailed DDI — RQ6 Evidence (real TWOSIDES)

> Every section below is generated from computed results. An RQ with no evidence is rejected by `RQAnswer.validate()`.

### RQ6 — Should disproportionality replace raw frequency as the filtering criterion?

**Hypothesis.** Disproportionality (PRR/ROR/IC025) flags rare-but-real signals that a frequency cut deletes; it is the stronger scientific inclusion rule.

**Experiment.** scripts/run_research_rq6.py -> signals_from_arrays over all 42.9M (pair,SE) contingency rows; aggregate per side effect; cross-tab frequency-deletion x disproportionality-signal

**Metrics.** n_signal_pairs, max_ic025, max_prr, deleted_but_signal_count

**Key results.**
  - labels_deleted_by_freq200: 7412
  - deleted_but_strong_signal: 2525
  - pct_of_deleted_that_are_signals: 34.1

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq6_freq_vs_signal_crosstab.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq6_deleted_but_signal_examples.csv`

**Answer (evidence-based).** Of the 7,412 side effects a >=200 frequency cut deletes, 2,525 are strong disproportionality SIGNALS (PRR>=2, IC025>0, A>=3) in >=1 real drug pair. Frequency filtering therefore discards statistically-supported signals that disproportionality keeps -- it is the scientifically weaker inclusion rule. The defensible rule combines a disproportionality signal (reliability) with severity weighting (importance).

**Limitations.** TWOSIDES is FAERS-derived (confounding-by-indication, reporting bias); a signal is evidence of disproportionate reporting, not proven causation. IC025 here uses the BCPNN shrinkage approximation.

**Next step.** RQ5: train the long-tail model on the full (signal-inclusive) label set and compare to the threshold baseline per band.


---
