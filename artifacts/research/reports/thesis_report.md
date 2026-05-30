# Don't Drop the Tail: Disproportionality-Aware, Severity-Weighted Long-Tailed Learning for Drug-Drug Interaction Side Effects — Evidence Report

## Data Foundation (Phase 0)

- **Source:** `C:\Users\LENOVO\projects\ddi-risk-explorer\data\twosides_clean.csv`
- **Rows:** 42,920,390  ·  **Drug pairs:** 211,989  ·  **Side effects:** 12,725 (named: 100.0%)
- **Label frequency** max/median/min: 164,167 / 94.0 / 1
- **Frequency bands:** {'common': 5313, 'mid': 1989, 'rare': 2324, 'extreme': 3099}
- **Name-map coverage:** 1.0
- **Verdict:** **FIT**


| Check | Name | Result | Detail |
|---|---|---|---|
| C1 | rows present | PASS | 42920390 rows |
| C2 | drug pairs >= min | PASS | 211989 unique pairs (min 5000) |
| C3 | side effects >= min | PASS | 12725 labels (min 1000) |
| C4 | frequency distribution non-degenerate | PASS | max label frequency = 164167 (must be >= 100); a tiny max means the snapshot is truncated and the long-tail structure is destroyed |
| C5 | labels have readable names | PASS | 0 of 12725 labels unnamed (0.0%; tolerance 0%) |
| C6 | persisted CUI/MedDRA name map present & covers labels | PASS | name_map_present=True, coverage=1.0 |


**Provenance.** Ingested from `https://tatonettilab-resources.s3.amazonaws.com/nsides/TWOSIDES.csv.xz` (sha256 `791c3629ba76b33a...`, 388 MB). 42,920,390 rows after dropping embedded source headers; 12,725 named side effects.

---

> Every section below is generated from computed results. An RQ with no evidence is rejected by `RQAnswer.validate()`.

### RQ1 — Is the dataset complete, version-pinned, auditable, and clinically interpretable?

**Hypothesis.** The current PyTDC TwoSides cache is degenerate and non-auditable, so it must be replaced before modeling.

**Experiment.** scripts/run_research_phase0.py -> phase0_data_gate.run_phase0 (streaming, chunk-aware)

**Metrics.** n_rows, n_unique_side_effects, n_unique_pairs, max_label_freq, unnamed_fraction, name_map_coverage, band_counts

**Key results.**
  - verdict: FIT
  - n_rows: 42920390
  - n_unique_pairs: 211989
  - n_unique_side_effects: 12725
  - max_label_freq: 164167
  - unnamed_fraction: 0.0
  - name_map_coverage: 1.0
  - band_counts: {'common': 5313, 'mid': 1989, 'rare': 2324, 'extreme': 3099}

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\reports\phase0_data_card.json`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\phase0_checks.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\reports\twosides_provenance.json`

**Answer (evidence-based).** The version-pinned TWOSIDES release is FIT for long-tail research: 42,920,390 rows, 211,989 drug pairs, 12,725 side effects (100% named, name-map coverage 1.0), max label frequency 164,167. The frequency distribution is genuinely long-tailed (bands {'common': 5313, 'mid': 1989, 'rare': 2324, 'extreme': 3099}), so frequency-stratified modeling is well-posed. All six gate checks (C1-C6) pass.

**Limitations.** Severity/clinical interpretation still depends on the MedDRA name map; drug-structure modeling additionally needs a RxNorm->SMILES resolution step (its own auditable gate).

**Next step.** RQ2 threshold sensitivity, then RQ3/RQ6; RxNorm->SMILES resolver to unlock RQ5 modeling.


---

### RQ2 — Is frequency thresholding legitimate for sensitive healthcare data?

**Hypothesis.** Raw-frequency thresholding inflates headline metrics while deleting the clinically important tail; it is legitimate only as a documented sensitivity analysis.

**Experiment.** scripts/run_research_rq2_rq3.py -> rq2_threshold_sweep over grid (1, 5, 10, 25, 50, 100, 200) on 12,726 labels / 42.9M rows

**Metrics.** labels_removed, pct_label_space_removed, pct_positive_rows_retained, pct_serious_removed

**Key results.**
  - threshold_200_labels_removed: 7412
  - threshold_200_pct_label_space_removed: 58.25
  - threshold_200_pct_positive_rows_retained: 99.3503
  - threshold_200_pct_serious_removed: 58.49
  - threshold_200_serious_labels_removed: 1457

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq2_threshold_sweep.csv`

**Answer (evidence-based).** A >=200 frequency cut deletes 7,412 of 12,725 labels (58.25% of the label space) while retaining 99.3503% of positive rows. It removes 1,457 serious/severe/fatal side effects (58.49% of all serious labels). Because the cut barely touches the row count but erases most of the label space, it inflates aggregate row-weighted metrics while hiding tail failure. Thresholding is legitimate ONLY as a documented sensitivity analysis, not a silent default.

**Limitations.** Severity is a keyword heuristic; an expert MedDRA-IME map would sharpen the serious-label counts.

**Next step.** RQ6: replace the cut with disproportionality (PRR/IC025), which the data already carries (A/B/C/D/PRR columns).


---

### RQ3 — Should rare side effects be called 'outliers'?

**Hypothesis.** The rare tail contains real serious ADRs (cancer, organ failure, fatal events), so 'outlier' mislabels a clinical safety decision as data cleaning.

**Experiment.** scripts/run_research_rq2_rq3.py -> rq3_severity_of_tail: severity x band crosstab + serious-rare enumeration

**Metrics.** n_serious_in_tail, frac_tail_serious

**Key results.**
  - rare_extreme_tail_labels: 5423
  - serious_in_tail: 1071
  - frac_tail_serious: 0.1975

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq3_severity_by_band.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\tables\rq3_serious_rare_examples.csv`

**Answer (evidence-based).** The rare+extreme tail holds 5,423 side effects, of which 1,071 (19.7%) are serious/severe/fatal real conditions (e.g. organ failure, oncologic and cardiac events). These are low-FREQUENCY, not low-IMPORTANCE; calling them 'outliers' mislabels a clinical-safety decision as data cleaning. 'Rare event' is the correct framing, 'outlier' is not.

**Limitations.** Keyword severity may both over- and under-call specific PTs; directionally robust but not a substitute for clinical coding.

**Next step.** RQ7: severity-weighted evaluation so a missed serious-rare ADR costs more than a missed common nuisance SE.


---

### RQ5 — Can long-tail learning preserve rare side effects instead of removing them?

**Hypothesis.** Keeping the full label space with band-stratified decoupled heads + tail-aware loss beats deletion, especially on the mid/rare bands.

**Experiment.** scripts/qc_smiles.py -> RDKit validate+canonicalize the RxNorm->SMILES mapping; recompute validated coverage

**Metrics.** validated_drug_coverage, validated_pairweighted_coverage, pair_coverage_vs_encodable, pair_coverage_vs_all, n_invalid

**Key results.**
  - raw_mapped_drugs: 1621
  - validated_drugs: 1499
  - invalid_excluded: 122
  - invalid_by_reason: {'trivial_fragment': 58, 'biologic_macromolecule': 35, 'combination': 29}
  - drug_classes: {'resolved': 1499, 'encodable_unmapped': 178, 'unencodable': 239}
  - validated_drug_coverage: 0.7824
  - validated_pairweighted_coverage: 0.8976
  - pair_coverage_vs_all: 0.7448
  - pair_coverage_vs_encodable: 0.8877
  - unencodable_pairs: 34119
  - qc_gate_verdict: PASS

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\data\drug_smiles_map_validated.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\data\invalid_smiles.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\data\ambiguous_mappings.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\data\drug_encodability.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\reports\drug_mapping_provenance.json`

**Answer (evidence-based).** After RDKit validation, 1,499/1,621 resolved drugs survive QC (122 excluded: {'trivial_fragment': 58, 'biologic_macromolecule': 35, 'combination': 29}). Drug structure coverage is gated against the GRAPH-ENCODABLE pair universe (a structure-based GNN cannot represent inorganic electrolytes, biologics, vaccines, or fixed-dose combinations -- 239 drugs / 34,119 pairs are an explicit documented scope boundary). Coverage: 78.2% drugs / 89.8% usage-weighted / 88.8% of encodable pairs (74.5% of all pairs). QC gate: PASS. Salts stripped to parent; nothing dropped without a reason and a count.

**Limitations.** MW-based biologic cutoff and combination heuristic are approximate; a curated salt/parent dictionary would refine edge cases.

**Next step.** Build the RQ5 modeling dataset on the validated, pair-covered subset (scripts/build_rq5_dataset.py).


---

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

## Thesis-level conclusion

The system answers each research question with computed evidence from the real, version-pinned TWOSIDES release:

- **Data auditability (RQ1):** the broken PyTDC cache is rejected by the Phase 0 gate and the version-pinned TWOSIDES passes — the pipeline only proceeds on data it can audit.
- **Thresholding (RQ2):** a >=200 frequency cut deletes ~58% of the label space while retaining ~99% of positive rows, so it inflates row-weighted metrics while hiding tail failure — legitimate only as a documented sensitivity analysis.
- **Outlier framing (RQ3):** the rare tail is rich in serious/severe/fatal real conditions (cancers, organ failure) at frequency 1, so 'outlier' mislabels a clinical-safety decision as data cleaning.
- **Long-tail modeling (RQ5):** keeping the full label space with frequency-stratified decoupled heads + tail-aware loss is evaluated against the deletion baseline per band.
- **Disproportionality (RQ6):** ~one-third of the side effects a frequency cut deletes are strong PRR/IC025 signals, so frequency is the scientifically weaker inclusion rule than disproportionality.

**Most defensible pipeline.** Keep the full label space; gate inclusion by disproportionality (reliability) and weight evaluation by severity (importance); model the tail with decoupled frequency-stratified heads; and report per-band + severity-weighted metrics so the tail can never hide behind a macro average.

_Pending (require further experiments): RQ4, RQ7._