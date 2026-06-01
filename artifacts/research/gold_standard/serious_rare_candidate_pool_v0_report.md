# Serious-Rare Candidate Pool v0 (INTERNAL — NOT a gold standard)

Internally generated candidate pool for LATER evidence-packet review and expert adjudication. No external corroboration, no expert review, no modeling/training. Model scores are prioritization context, NOT evidence. Unsupported controls are NOT true negatives (absence of report != true absence).

**Counts:** 335 candidates — unsupported_control=200, candidate_positive_unverified=80, common_control=30, hard_negative_candidate=25

## Counts by facet

- severity: {'severe': 174, 'serious': 135, 'moderate': 22, 'fatal': 3, 'mild': 1}
- band: {'rare': 157, 'extreme': 148, 'common': 30}
- source: {'no_internal_support': 200, 'twosides_positive+rq6_signal': 78, 'common_label_same_pair': 30, 'similar_pair_same_label_no_support': 25, 'twosides_positive': 2}
- evidence_grade_initial: {'provisional_D_unsupported': 225, 'provisional_B_candidate': 78, 'not_applicable_common_control': 30, 'provisional_C_candidate': 2}
- adjudication_status: {'not_adjudicated': 335}
- priority bucket: {'high': 161, 'low': 109, 'medium': 65}

## Coverage

- unique pairs: 102
- unique drugs: 113
- unique MedDRA labels: 285
- unique serious-rare labels (positives): 71

## Top 20 provisional positive candidates

| candidate_id | drug_1_name | drug_2_name | side_effect_name | severity | frequency_band | rq6_signal_available | prr | ic025 | model_score | phase4_priority_bucket | evidence_grade_initial |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CAND-0019 | Aspirin | Omeprazole | Myocardial strain | serious | rare | True | 40.0 | 1.3986 | 0.5003 | high | provisional_B_candidate |
| CAND-0016 | Acetaminophen | levothyroxine | Thromboembolic stroke | severe | rare | True | 40.0 | 1.3984 | 0.4476 | high | provisional_B_candidate |
| CAND-0037 | Furosemide | clopidogrel | Pulmonary hypertensive crisis | serious | rare | True | 170.0 | 2.4378 | 0.4257 | high | provisional_B_candidate |
| CAND-0032 | atorvastatin | zolpidem | Radiation necrosis | severe | rare | True | 30.0 | 1.1219 | 0.3745 | high | provisional_B_candidate |
| CAND-0030 | Omeprazole | Alprazolam | Malignant neoplasm of spinal cord | severe | rare | True | 40.0 | 1.3973 | 0.3615 | high | provisional_B_candidate |
| CAND-0052 | Aspirin | Clonazepam | Chronic hepatitis C | serious | rare | True | 40.0 | 1.3974 | 0.3507 | high | provisional_B_candidate |
| CAND-0072 | Amlodipine | Vitamin D | Follicle centre lymphoma, follicular grade I, II, III | severe | rare | True | 30.0 | 1.122 | 0.3457 | high | provisional_B_candidate |
| CAND-0048 | pantoprazole | Metoprolol | Respiratory muscle weakness | serious | rare | True | 50.0 | 1.598 | 0.3359 | high | provisional_B_candidate |
| CAND-0051 | Aspirin | clopidogrel | Basilar artery thrombosis | serious | rare | True | 30.0 | 1.1218 | 0.3353 | high | provisional_B_candidate |
| CAND-0056 | Furosemide | formoterol | Renal interstitial fibrosis | serious | rare | True | 50.0 | 1.5984 | 0.3272 | high | provisional_B_candidate |
| CAND-0043 | Aspirin | Simvastatin | Reactive psychosis | serious | rare | True | 30.0 | 1.1099 | 0.3249 | high | provisional_B_candidate |
| CAND-0073 | Vitamin D | levothyroxine | Subclavian artery thrombosis | serious | rare | True | 30.0 | 1.1211 | 0.3221 | high | provisional_B_candidate |
| CAND-0026 | Warfarin | levothyroxine | Optic nerve neoplasm | severe | rare | True | 30.0 | 1.1217 | 0.3175 | high | provisional_B_candidate |
| CAND-0027 | Furosemide | clopidogrel | Cardiac monitoring | serious | rare | True | 20.0 | 0.9408 | 0.3171 | high | provisional_B_candidate |
| CAND-0040 | lenalidomide | levothyroxine | Invasive lobular breast carcinoma | severe | rare | True | 40.0 | 2.0847 | 0.3133 | high | provisional_B_candidate |
| CAND-0007 | Acetaminophen | Clonazepam | Vulval oedema | serious | rare | True | 20.0 | 0.9395 | 0.302 | high | provisional_B_candidate |
| CAND-0063 | Vitamin D | Calcium | Pulmonary pain | serious | rare | True | 20.0 | 1.6716 | 0.297 | high | provisional_B_candidate |
| CAND-0079 | Acetaminophen | Dexamethasone | Neuropathic ulcer | serious | rare | True | 20.0 | 0.9406 | 0.2902 | high | provisional_B_candidate |
| CAND-0042 | Amlodipine | Sulfamethoxazole | Medulloblastoma recurrent | severe | rare | True | 30.0 | 1.1187 | 0.2723 | high | provisional_B_candidate |
| CAND-0071 | Simvastatin | Vitamin D | Periorbital haemorrhage | severe | rare | True | 30.0 | 1.122 | 0.2698 | high | provisional_B_candidate |

## Top 20 controls / hard negatives

| candidate_id | drug_1_name | drug_2_name | side_effect_name | positive_negative_control_label | twosides_positive | rq6_signal_available | model_score | evidence_grade_initial |
|---|---|---|---|---|---|---|---|---|
| UNSU-0081 | Folic Acid | Potassium Chloride | Hepatic artery aneurysm | unsupported_control | False | False | 0.3042 | provisional_D_unsupported |
| UNSU-0082 | Folic Acid | Potassium Chloride | Allergic hepatitis | unsupported_control | False | False | 0.1614 | provisional_D_unsupported |
| UNSU-0083 | Folic Acid | Potassium Chloride | Hepatic infection fungal | unsupported_control | False | False | 0.1732 | provisional_D_unsupported |
| UNSU-0084 | Folic Acid | Potassium Chloride | Liver carcinoma ruptured | unsupported_control | False | False | 0.2714 | provisional_D_unsupported |
| UNSU-0085 | Folic Acid | Potassium Chloride | Skin cancer metastatic | unsupported_control | False | False | 0.2423 | provisional_D_unsupported |
| UNSU-0086 | Folic Acid | Potassium Chloride | Ovarian vein thrombosis | unsupported_control | False | False | 0.2406 | provisional_D_unsupported |
| UNSU-0087 | Folic Acid | Potassium Chloride | Umbilical haemorrhage | unsupported_control | False | False | 0.2237 | provisional_D_unsupported |
| UNSU-0088 | Folic Acid | Potassium Chloride | Adrenal cortex dysplasia | unsupported_control | False | False | 0.2518 | provisional_D_unsupported |
| UNSU-0089 | Folic Acid | Potassium Chloride | Follicle centre lymphoma, follicular grade I, II, III stage IV | unsupported_control | False | False | 0.2444 | provisional_D_unsupported |
| UNSU-0090 | Folic Acid | Potassium Chloride | Pharyngeal cancer stage unspecified | unsupported_control | False | False | 0.2995 | provisional_D_unsupported |
| UNSU-0091 | Folic Acid | Potassium Chloride | Cerebral haemorrhage traumatic | unsupported_control | False | False | 0.2732 | provisional_D_unsupported |
| UNSU-0092 | Folic Acid | Potassium Chloride | Glottis carcinoma | unsupported_control | False | False | 0.2021 | provisional_D_unsupported |
| UNSU-0093 | Ribavirin | peginterferon alfa-2a | Neonatal tachycardia | unsupported_control | False | False | 0.1492 | provisional_D_unsupported |
| UNSU-0094 | Ribavirin | peginterferon alfa-2a | Foetal placental thrombosis | unsupported_control | False | False | 0.1363 | provisional_D_unsupported |
| UNSU-0095 | Ribavirin | peginterferon alfa-2a | Peritoneal necrosis | unsupported_control | False | False | 0.14 | provisional_D_unsupported |
| UNSU-0096 | Ribavirin | peginterferon alfa-2a | Pulmonary arterial wedge pressure decreased | unsupported_control | False | False | 0.1388 | provisional_D_unsupported |
| UNSU-0097 | Ribavirin | peginterferon alfa-2a | Lobular breast carcinoma in situ | unsupported_control | False | False | 0.1359 | provisional_D_unsupported |
| UNSU-0098 | Ribavirin | peginterferon alfa-2a | Benign neoplasm of prostate | unsupported_control | False | False | 0.1282 | provisional_D_unsupported |
| UNSU-0099 | Ribavirin | peginterferon alfa-2a | Gastric cancer stage II | unsupported_control | False | False | 0.1187 | provisional_D_unsupported |
| UNSU-0100 | Ribavirin | peginterferon alfa-2a | Renal adenoma | unsupported_control | False | False | 0.1557 | provisional_D_unsupported |

## Limitations (explicit)

- **NOT a gold standard.** Internal evidence only; no external corroboration; no expert adjudication.
- **Unsupported controls are NOT true negatives** — absence of a TWOSIDES report is not proof of non-association.
- **Model scores are NOT evidence** — uncalibrated ranking/prioritization context only (Phase-4 noise floor).
- **ROR is null** (not computed; RQ6 provides PRR + IC025 only).
- Provisional evidence grades (B/C/D/U) are pre-adjudication and will be confirmed or overridden by review.

## Next step

Evidence-packet generation for manual/external review and dual-reviewer adjudication (per the accepted spec). No external scraping until explicitly approved.
