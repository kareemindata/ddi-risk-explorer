# Post-Fan-Out Candidate-Pool Refinement v0.1 (triage; NOT adjudication)

## Guardrails
- This is NOT adjudication. NOT a gold standard yet.
- External evidence is NOT proof; FAERS disproportionality is NOT causality.
- Unsupported controls are NOT true negatives.
- Malignancy flags are CONFOUNDING-RISK flags, not falsification.
- No candidate deleted, none upgraded to confirmed/probable by code. Human/expert review still required.

## Original v0 pool counts

- {'unsupported_control': 200, 'candidate_positive_unverified': 80, 'common_control': 30, 'hard_negative_candidate': 25}

## Malignancy / indication-confounding audit (provisional positives)

- positives audited: 80
- flagged plausible indication confounding: 30
- kept clean (keep_for_adjudication): 31
- keep_but_flag_confounding: 20
- deprioritize_for_v0_positive_set: 11
- move_to_uncertain_review_bucket: 18

## Control-purity reclassification (unsupported controls w/ FAERS signal)

- reclassified: 19 of 200 unsupported controls
- move_to_candidate_for_adjudication: 1
- move_to_uncertain_control: 18

## Updated counts

- by revised_candidate_type: {'unsupported_control': 181, 'positive_clean': 31, 'common_control': 30, 'uncertain_positive': 29, 'hard_negative_candidate': 25, 'positive_confounding_flagged': 20, 'uncertain_control': 18, 'candidate_from_control': 1}
- by evidence grade (UNCHANGED): {'provisional_D_unsupported': 225, 'provisional_B_candidate': 78, 'not_applicable_common_control': 30, 'provisional_C_candidate': 2}
- by review bucket: {'C_control_purity': 225, 'B_uncertainty_confounding': 45, 'other': 30, 'A_strong_positive': 27, 'D_demo': 8}

## Examples

**Strong positive candidate (clean):** CAND-0001 | Phenytoin | Valproate | Radiation necrosis | keep_for_adjudication; CAND-0012 | tenofovir disoproxil | Atazanavir | Placental infarction | keep_for_adjudication; CAND-0013 | Doxorubicin | Vincristine | Myocardial haemorrhage | keep_for_adjudication

**Likely confounded malignancy candidate:** CAND-0002 | Ondansetron | Methotrexate | Medulloblastoma recurrent | keep_but_flag_confounding; CAND-0004 | Lisinopril | Omeprazole | Biliary cancer metastatic | keep_but_flag_confounding; CAND-0022 | Cyclophosphamide | Doxorubicin | Erythroleukaemia | keep_but_flag_confounding

**Unsupported control w/ unexpected FAERS evidence:** UNSU-0139 | Prednisone+Doxorubicin -> Ovarian epithelial cancer metastatic (PRR 36.544) -> move_to_uncertain_control; UNSU-0141 | Calcium+Methotrexate -> Small intestine adenocarcinoma (PRR 3.688) -> move_to_uncertain_control; UNSU-0150 | Calcium+Methotrexate -> Thrombosed varicose vein (PRR 12.466) -> move_to_uncertain_control

**Clean control retained (no external signal):** UNSU-0081 | Folic Acid+Potassium Chloride -> Hepatic artery aneurysm; UNSU-0082 | Folic Acid+Potassium Chloride -> Allergic hepatitis; UNSU-0083 | Folic Acid+Potassium Chloride -> Hepatic infection fungal

## Files
- malignancy_confounding_audit_v0.csv/_report.md
- control_purity_reclassification_v0.csv/_report.md
- serious_rare_candidate_pool_v0_1.csv (+ summary.json) — v0 PRESERVED
- review_queue_v0_1.csv

## Next step
- Human dual-reviewer adjudication on review_queue_v0_1 (priority A->D), using the evidence packets + adjudication template. No grade changes by code.
