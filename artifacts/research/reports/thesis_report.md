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

**Experiment.** scripts/run_rq5_fulldata_experiments.py (Stage 1, cold-drug): full-data multi-modal, no pair removed. A=threshold-delete; B=full id/name/category (no graph); C=full hybrid; D=graph-only ABLATION; E=full hybrid+ASL. Frozen GINE graph branch + learned id/name/category branches + modality flags.

**Metrics.** per_band_ap, serious_rare_ap, macro_ap, micro_ap, recall_at_k, label coverage (Table 2)

**Key results.**
  - pairs_used_full: 211989
  - pairs_used_graph_only_ablation: 157889
  - A_deleted_labels: 8041
  - A_common_ap: 0.0714
  - B_common_ap: 0.0511
  - B_macro_ap: 0.0227
  - C_common_ap: 0.0701
  - C_macro_ap: 0.0312
  - D_macro_ap: 0.0302
  - D_evaluated_labels: 10565
  - C_evaluated_labels: 10773
  - E_rare_ap: 0.0039
  - C_rare_ap: 0.0009
  - E_serious_rare_ap: 0.002
  - C_serious_rare_ap: 0.0006
  - asl_tail_lift_rare_x: 4.2
  - asl_serious_rare_lift_x: 3.4
  - split_absent_labels: 457
  - split_absent_serious: 97
  - random_C_macro_ap: 0.2372
  - random_C_micro_ap: 0.6983
  - random_C_vs_B_vs_D_macro: [0.2302, 0.2372, 0.1918]
  - random_E_serious_rare_ap: 0.0944
  - random_C_serious_rare_ap: 0.0659

**Evidence artifacts.**
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_full_headtohead.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_full_label_coverage.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_full_metrics.json`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_full_data_manifest.json`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_pair_modality_map.csv`
  - `C:\Users\LENOVO\projects\ddi-risk-explorer\artifacts\research\rq5\rq5_drug_representation_map.csv`

**Answer (evidence-based).** RQ5 full-data, multi-modal (Stage 1). The system preserves ALL 211,989 TWOSIDES pairs and 42.92M associations -- no pair is removed. **Non-graph-encodable drugs are not discarded. They are outside the molecular-graph branch, but remain inside the full RQ5 system through identifier, name-text, and encodability-category representations. Therefore, the system preserves the full TWOSIDES pair space while still using molecular graphs where chemically meaningful.** Findings: (A) threshold-deletion removes 8,041 labels (63% of the space) -- ALL mid/rare/extreme/serious-rare -- so its apparent common-band AUPRC (0.0714) is achieved purely by narrowing the label space; it predicts none of the clinical tail. (B) full-data WITHOUT graphs is feasible (common AUPRC 0.0511, all 12,725 labels modelable). (C) adding graph features where available lifts common AUPRC to 0.0701 and macro to 0.0312 -- graphs help without dropping any pair. (D) the graph-only ABLATION (157,889 pairs) is slightly WORSE (macro 0.0302 vs 0.0312) and covers fewer evaluated labels (10565 vs 10773) and fewer serious-rare labels -- restricting to graph-encodable pairs loses coverage AND gains nothing, vindicating full-data. (E) ASL improves the tail 4.2x on rare and ~3.4x on serious-rare over BCE, with a small common-label trade-off -- supporting tail preservation with imbalance-aware learning. Absolute AUPRC is low (cold-drug + frozen features + simple heads); the Stage-1 finding is the relative comparison, not absolute tail performance.

**Limitations.** Stage 1: frozen GINE features, simple heads, single seed, cold-drug split only. 457 reachable labels (97 serious) have zero train positives under cold-drug split -- a split limitation in Table 2, never used to penalize a model. Random-split sanity benchmark not yet run. Name-text branch is a learned bag-of-tokens, not a pretrained text encoder.

**Next step.** Stage 3 is exhausted at the frozen-feature/head level. Best results: single-head ASL (clinical-tail priority) and 3B-transfer (aggregate). To genuinely lift the serious-rare tail the next levers are NOT more head/semantic tweaks but: (a) rich clinical label semantics (biomedical encoder over MedDRA definitions/relations), (b) unfreezing/fine-tuning the encoder, (c) multi-seed CIs to confirm the small tail differences.

**Stage 1 Scope Boundary.** Frozen drug features (pretrained GINE graph branch + learned id/name/category) and simple multi-label heads. Tests delete-vs-keep and full-data feasibility only; does NOT yet test the full proposed long-tail architecture. Conclusions limited to: (a) tail preservation is feasible on the FULL pair space, (b) graphs help where available without dropping pairs, (c) the graph-only restriction loses coverage, (d) ASL improves the full-label tail. Next stage: DB loss, focal loss, frequency-stratified heads, transfer init, label semantics.

**Failure Interpretation Rule.** Where an imbalance-aware loss does not beat BCE on a band, interpret as *'simple head-only imbalance correction is insufficient there'*, NOT *'rare-label preservation failed'*. The core delete-vs-keep finding (deletion cannot predict the tail at all; full data keeps every pair) is independent of which keep-the-tail loss wins.

**Cold vs Random Split Interpretation.** Random-split performance is expected to be higher because train and test share drug identities and distributional structure. Therefore, random split is used only as a benchmark sanity check. Cold-drug split remains the main evidence for generalization to unseen drugs. Stability of the delete-vs-keep pattern across both splits strengthens the Stage 1 conclusion, but random split does not replace cold-drug evidence.

The five locked questions, answered across both splits:
1. Same qualitative pattern? YES. Both splits reproduce it.
2. ASL still improves rare/extreme/serious-rare vs BCE? YES on both (cold serious-rare 0.002 vs 0.0006; random 0.0944 vs 0.0659). Larger lift on cold, where the tail is harder.
3. Threshold-delete still artificially strong via narrowing? YES. On both splits arm A's high common-band macro is computed over the retained common labels only after deleting ~61-63% of the label space; it predicts none of the clinical tail.
4. Graph-only remains an ablation? YES. Arm D is never the main system (cold macro 0.0302 vs hybrid 0.0312; random 0.1918 vs 0.2372) and covers fewer labels.
5. Full-data hybrid preferred no-drop direction? YES. Hybrid (C) is best of the keep-all BCE arms on both splits and keeps every pair.

Honest nuance: the B-vs-D ordering flips by split -- on cold-drug, graph-only (D) beats id/name/category (B) because the id embedding is useless for UNSEEN drugs while molecular structure generalizes; on random, B beats D because id memorizes SEEN drugs. This flip is exactly why the hybrid wins on both: it uses graph where it generalizes and id/name where it memorizes. No claim is split-contradicted; the result is directionally stable.

**Stage 2 Implementation Sanity.** Weighted-BCE and Distribution-Balanced loss carry tensor buffers (pos_weight / rebalance / class-bias). The initial 8-arm run exposed a CPU/CUDA device mismatch in those losses before ANY result was accepted; it was fixed by moving the loss buffers to the active device. No Stage 2 conclusion was drawn from the failed run -- the final table is from the corrected rerun only.

**Stage 2 Loss Selection.** Comparison of the full-data hybrid arms (C=BCE, E=ASL, F=Weighted-BCE, G=Focal, H=Distribution-Balanced); A is the threshold-delete reference and D the graph-only ablation, neither a candidate. Selection priority: (1) serious-rare AUPRC + Recall@15, (2) rare/extreme AUPRC, (3) common not collapsing, (4) micro/Precision@15 reasonable, (5) numerical stability / no all-positive behavior. Selected for Stage 3: **ASL** (E_fulldata_hybrid_asl). It leads the full-data hybrid arms on serious-rare AUPRC (0.0020) + Recall@15 (0.1420) without collapsing common AUPRC (0.0649) or micro (0.3372); stability: stable. Weighted-BCE is NOT selected: micro collapse (0.135 vs BCE 0.350) -- inverse-frequency weighting over-weighted rare labels and collapsed micro/precision (over-aggressive, unstable). Distribution-Balanced loss is stable but modest on the tail (serious-rare 0.0008, rare 0.0011), behind the selected loss -> not selected. See rq5_stage2_loss_comparison.csv (with Precision@15 + Stability Notes) for the full table. Stage 2 selects a loss only; the stratified-head + transfer-init architecture remains Stage 3.

**Stage 2 Implementation Sanity.** Weighted-BCE and Distribution-Balanced loss carry tensor buffers (pos_weight / rebalance / class-bias). The initial 8-arm run exposed a CPU/CUDA device mismatch in those losses before ANY result was accepted; it was fixed by moving the loss buffers to the active device. No Stage 2 conclusion was drawn from the failed run -- the final table is from the corrected rerun only.

**Stage 2 Loss Selection.** Comparison of the full-data hybrid arms (C=BCE, E=ASL, F=Weighted-BCE, G=Focal, H=Distribution-Balanced); A is the threshold-delete reference and D the graph-only ablation, neither a candidate. Selection priority: (1) serious-rare AUPRC + Recall@15, (2) rare/extreme AUPRC, (3) common not collapsing, (4) micro/Precision@15 reasonable, (5) numerical stability / no all-positive behavior. Selected for Stage 3: **ASL** (E_fulldata_hybrid_asl). It leads the full-data hybrid arms on serious-rare AUPRC (0.0020) + Recall@15 (0.1420) without collapsing common AUPRC (0.0649) or micro (0.3372); stability: stable. Sensitivity arm carried into Stage 3: **Focal** (G_fulldata_hybrid_focal) -- complementary profile (best common AUPRC 0.0724 vs primary 0.0649, near-tie Recall@15). It tests whether a common-favouring tradeoff helps once stronger architectures are added. Weighted-BCE is NOT selected: micro collapse (0.135 vs BCE 0.350) -- inverse-frequency weighting over-weighted rare labels and collapsed micro/precision (over-aggressive, unstable). Distribution-Balanced loss is stable but modest on the tail (serious-rare 0.0008, rare 0.0011), behind the selected loss -> not selected. See rq5_stage2_loss_comparison.csv (with Precision@15 + Stability Notes) for the full table. Stage 2 selects a loss only; the stratified-head + transfer-init architecture remains Stage 3.

**Stage 3A — Frequency-Stratified Parallel Heads (ASL).** Full-data multi-modal system, all 211,989 pairs, shared representation, PARALLEL band heads (common/mid/rare/extreme) trained with per-band ASL (decoupling, not a cascade). Six sanity checks pass (no NaN/inf, no explosion, no all-positive behaviour, head-routing covers all 12,725 labels exactly once, bands from TRAIN prevalence only, no common/micro collapse). Stage 3A (frequency-stratified PARALLEL heads + ASL) does NOT beat the Stage 2 single-head ASL baseline -- it is modestly WORSE on every metric (serious-rare 0.0004 vs 0.0020; rare 0.0005 vs 0.0039; macro 0.0268 vs 0.0304) while staying stable (no NaN, no collapse: common 0.93x, micro 0.99x of ASL). Per the locked rule this is NOT a failure of the long-tail idea -- it shows stratification ALONE is insufficient. Mechanism (from the signal analysis): the rare/extreme heads are STARVED of positive signal -- the extreme head must learn 3,711 labels from ~11,262 total train positives (median 2 per label). Splitting labels into dedicated per-band heads removes the implicit cross-label sharing a joint head provides, and there is too little per-band signal to train dedicated heads from scratch. This is exactly the motivation for Stage 3B transfer initialization: warm-start the starved rare/extreme heads from the trained common head's shared trunk so they do not learn from noise. Proceed to Stage 3B as the next lever (single-head ASL remains the current best deployable baseline until a stratified variant beats it). See rq5_stage3a_vs_stage2.csv, rq5_stage3a_delta.csv, rq5_stage3a_ap_thresholds.csv, rq5_stage3a_perlabel_ap.csv.

**Stage 3B — Transfer-Initialized Stratified Heads (ASL).** Two-phase: (P1) train all heads jointly so the common head learns a good shared trunk; (transfer) warm-start mid/rare/extreme TRUNKS from the common head, final classifier left fresh+zero-bias (decoupling -- bias cannot leak, verified); (P2) retrain all heads with ASL. Parallel heads, no cascade, full-data no-drop. Stage 3B (TRANSFER-initialized stratified parallel heads + ASL) -- all 7 sanity checks pass, incl. the bias-leak guard: the common head's label-frequency bias did NOT enter the rare classifier (its final layer is left fresh + zero-biased; only the shared trunk transferred). RESULT: transfer-init CLEARLY recovers the signal that stratification-from-scratch lost -- 3B beats 3A on every metric (serious-rare 0.0017 vs 0.0004 = 4.4x; rare 0.0023 vs 0.0005 = 4.8x). So the Stage-3A starvation diagnosis was correct and transfer is the right fix. Versus single-head ASL it is a SPLIT result: 3B is now the best AGGREGATE model (macro 0.0336 vs 0.0304, micro 0.3411 vs 0.3372, common 0.0739 vs 0.0649, Recall@15 + Precision@15 both higher, NO common/micro collapse -- common improved 1.14x), and it brings MORE individual serious-rare labels to a usable AP (AP>0.05: 5 serious-rare labels vs Stage-3A's 0). BUT on the clinical-tail BAND macro-AP -- the locked priority -- single-head ASL keeps a slight edge (serious-rare 0.0020 vs 0.0017; rare 0.0039 vs 0.0023). Per the locked rule: transfer helps stratified heads recover signal, but single-head ASL remains the best deployable baseline on the serious-rare clinical priority so far. Head stratification is now competitive (and better in aggregate) once transfer-init fixes starvation, but the remaining tail gap is small and not closed by head splitting -- the next lever for the serious-rare tail is Stage 3C LABEL SEMANTICS (MedDRA/name-text embeddings for extreme-rare labels), not more head splitting. See rq5_stage3b_3way.csv, rq5_stage3b_delta.csv, rq5_stage3b_ap_thresholds.csv, rq5_stage3b_perlabel_ap.csv.

**Stage 3C — Transfer-Init Stratified Heads + Label Semantics (ASL).** Stage-3B base + a label-embedding projection added to each band classifier (logit = base_linear(trunk) + sem_scale*(trunk@P)@E_band.T; P shared/learned, E_band = fixed MedDRA-name LSA embedding; learned sem_scale=0.1162). Parallel heads, no cascade, full-data no-drop. Stage 3C (transfer-init stratified heads + ASL + LEXICAL label semantics) -- all 9 sanity checks pass incl. the two-sided transfer guard (final_unchanged=True, trunk_changed=True) and semantic-leakage check (names only). RESULT: label semantics did NOT close the residual tail gap -- it WIDENED it. Versus Stage 3B the tail collapses back toward scratch level (serious-rare 0.0004 vs 3B 0.0017; rare 0.0004 vs 0.0023; extreme 0.0002 vs 0.0011) while aggregate is ~flat vs 3B (micro +0.0009, macro -0.001, common ~same). So it is NOT a clinical-tail win (serious-rare did not improve over 3B OR ASL) and not even a clean aggregate win over 3B. Mechanism (helped/not-helped, no cherry-pick): 275 serious-rare labels helped, 546 HURT. Semantics helped a MINORITY of rare labels with genuine lexical-clinical relatives (e.g. Malignant nervous system neoplasm +0.0158, Medulloblastoma +0.0046 -- the cancer/neoplasm token family), but HURT MORE labels by coupling them to lexical false-friends, destroying some that 3B had learned well (Pleural fistula 0.3334->0.0056; Cerebral haemorrhage foetal 0.0833->0.0003). The shared projection forces lexically-similar labels to share classifier structure; surface token overlap aligns with clinical relatedness only sometimes (cancer families) and otherwise injects noise via generic shared tokens ('haemorrhage', 'fistula', 'reaction'). LIMITATION (explicit): label semantics were derived from NAMES ONLY, not rich clinical definitions, so the semantic signal is shallow/lexical. This does NOT refute the label-semantics hypothesis -- it shows LEXICAL name semantics is insufficient (and net-harmful) for the rare tail; a biomedical text encoder over MedDRA definitions / concept relations would be needed to test it properly. DEPLOYABLE BASELINES UNCHANGED: single-head ASL (Stage 2) remains best on the serious-rare clinical priority; Stage 3B (transfer, no semantics) remains best aggregate. (Single seed, frozen-feature/head-level.) See rq5_stage3c_3way.csv, rq5_stage3c_delta.csv, rq5_stage3c_ap_thresholds.csv, rq5_stage3c_helped_nothelped.csv, rq5_label_semantic_card.json.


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

## RQ5 — Final Stage 1-3 Synthesis (full-data, multi-modal, no pair removed)

### A. Evidence timeline (cold-drug; serious-rare = clinical priority)

| Stage | Common AUPRC | Rare AUPRC | Serious-Rare AUPRC | Macro AUPRC | Micro AUPRC |
|---|---|---|---|---|---|
| Stage 1 — full no-graph (B, BCE) | 0.0511 | 0.0007 | 0.0007 | 0.0227 | 0.3327 |
| Stage 1 — full hybrid (C, BCE) | 0.0701 | 0.0009 | 0.0006 | 0.0312 | 0.3502 |
| Stage 2 — single-head ASL (E) | 0.0649 | 0.0039 | 0.0020 | 0.0304 | 0.3372 |
| Stage 3A — stratified scratch | 0.0606 | 0.0005 | 0.0004 | 0.0268 | 0.3333 |
| Stage 3B — stratified TRANSFER | 0.0739 | 0.0023 | 0.0017 | 0.0336 | 0.3411 |
| Stage 3C — transfer + lexical semantics | 0.0738 | 0.0004 | 0.0004 | 0.0326 | 0.3420 |

### B. Model decision table

| Model | Main finding | Strength | Weakness | Status |
|---|---|---|---|---|
| Threshold-delete (freq>=200) | deletes 58-63% of labels incl. the entire tail | high common-band macro on the kept slice | cannot predict any deleted tail label; label-space narrowing | REFERENCE only |
| Graph-only (two-graph pairs) | drops 25.5% of pairs; worse than full hybrid | pure structure signal | loses coverage + tail labels; never the main system | ABLATION only |
| Full no-graph (id/name/cat, BCE) | full-data feasible without graphs | proves no-drop is possible | weaker than hybrid; BCE ignores imbalance | superseded |
| Full hybrid (BCE) | graphs help where available, no pair dropped | best BCE common/micro | BCE ignores tail imbalance | superseded by ASL |
| Weighted-BCE | inverse-freq weighting over-aggressive | tries to upweight tail | micro/precision/recall COLLAPSE (unstable) | REJECTED (unstable) |
| Focal | stable, common-favouring | best common/macro among Stage-2 losses | tail below ASL | sensitivity arm |
| Distribution-Balanced | stable but modest tail lift | stable | behind ASL on serious-rare/rare | not selected |
| Single-head ASL | best on the serious-rare CLINICAL PRIORITY | best serious-rare + rare/extreme band AUPRC; stable | common slightly below hybrid; absolute AUPRC low | **DEPLOYABLE clinical-tail baseline** |
| Stratified scratch heads | stratification ALONE insufficient | stable, decoupled | rare/extreme heads STARVED of positive signal -> worse than ASL | REJECTED (under-signaled) |
| Transfer-init stratified heads | transfer recovers the scratch signal (4-5x) | **best aggregate** (macro/micro/common/R@15/P@15); no collapse; bias-leak-proof | still slightly behind ASL on serious-rare/rare band AUPRC | **BEST AGGREGATE architecture** |
| + Lexical label semantics | lexical name semantics WIDENS the tail gap | helps a minority with lexical-clinical relatives | couples labels to lexical false-friends; tail HURT (275 helped / 546 hurt) | REJECTED (lexical insufficient) |

### C. Final recommended model statuses

- **Clinical-tail baseline (deployable):** Stage 2 single-head ASL — best serious-rare + rare band AUPRC.
- **Best aggregate architecture:** Stage 3B transfer-initialized stratified heads — best macro/micro/common/Recall@15/Precision@15, but slightly behind ASL on serious-rare/rare.
- **Rejected variants:** Stage 3A scratch heads (under-signaled), Stage 3C lexical semantics (tail-harmful), weighted-BCE (unstable), graph-only (ablation), threshold-delete (label-space narrowing).
- **Future-work variants:** rich biomedical label semantics, encoder fine-tuning, multi-seed CIs.

### D. Final RQ5 question

> *Can we preserve the full TWOSIDES pair space and improve long-tail side-effect modeling without deleting rare or difficult medical data?*

### E. Final answer (conservative)

- **Yes — full-data, no-drop modeling is feasible.** All 211,989 pairs and 12,725 reachable labels are modeled; non-graph drugs (electrolytes, biologics, vaccines, combinations) are kept via id/name/category representations, not deleted.
- **Imbalance-aware ASL substantially improves tail preservation over BCE** (serious-rare 0.0020 vs BCE 0.0006; rare 0.0039 vs 0.0009).
- **Transfer-initialized stratified heads improve aggregate performance and recover the failed scratch-head signal** (4-5x over scratch), becoming the best aggregate architecture.
- **But the best serious-rare clinical-tail metric remains single-head ASL** — head stratification, even with transfer, does not beat it on the clinical priority.
- **Lexical label-name semantics is insufficient and can WIDEN the tail gap** (net-harmful: 275 helped / 546 hurt among serious-rare labels).
- **Richer biomedical label semantics and encoder fine-tuning are future work.**

### F. Limitations

- Single seed (no confidence intervals yet).
- Frozen-feature / head-level experiments (encoder not fine-tuned).
- Lexical-only label semantics (MedDRA names, no definitions).
- No MedDRA definitions / ontology (UMLS) relations used.
- No multi-seed confidence intervals — small tail differences are not yet significance-tested.
- Low absolute AUPRC in the cold-drug setting (honest hard inductive split).
- Serious-rare metrics are fragile: positives are extremely sparse (extreme band ~2 train positives/label).

### G. Next-lever recommendations

1. Multi-seed confidence intervals for Stage 2 ASL and Stage 3B (confirm the small tail/aggregate gaps).
2. Rich clinical label semantics using MedDRA definitions / hierarchy / UMLS relations (replace lexical TF-IDF).
3. Encoder fine-tuning (unfreeze the GINE encoder; current results are frozen-feature).
4. Calibration + thresholding for serious-rare alerts (clinical decision support).
5. Optional random-split confirmation for Stage 3B only if needed.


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