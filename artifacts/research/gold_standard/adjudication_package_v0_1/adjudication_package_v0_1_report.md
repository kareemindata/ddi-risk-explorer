# Adjudication Package v0.1 — Summary & Readiness

Preparation ONLY. No gold-standard labels created. No candidate confirmed/probable/unsupported by code. Model scores are context only. External evidence supports review but does not decide truth. Human expert dual-review is required.

## Contents
- adjudication_reviewer_guide_v0_1.md
- adjudication_form_v0_1.csv (+ ALLOWED_VALUES.json)
- batch_A/B/C/D_*.csv
- packets/<candidate_id>.md
- adjudication_conflict_resolution_v0_1.md
- adjudication_tracking_v0_1.csv

## Counts

- candidates packaged for review (batches A-D): 305
- markdown packets generated: 305
- by review bucket: {'C_control_purity': 225, 'B_uncertainty_confounding': 45, 'other': 30, 'A_strong_positive': 27, 'D_demo': 8}
- by provisional grade: {'provisional_D_unsupported': 225, 'provisional_B_candidate': 78, 'not_applicable_common_control': 30, 'provisional_C_candidate': 2}
- by revised candidate type: {'unsupported_control': 181, 'positive_clean': 31, 'common_control': 30, 'uncertain_positive': 29, 'hard_negative_candidate': 25, 'positive_confounding_flagged': 20, 'uncertain_control': 18, 'candidate_from_control': 1}
- by confounding flag: {False: 305, True: 30}
- by control purity flag: {False: 316, True: 19}

## Readiness checklist

- [x] reviewer guide written
- [x] form template + allowed values
- [x] 4 review batches (A/B/C/D)
- [x] 305 human-readable packets
- [x] conflict-resolution protocol
- [x] tracking sheet (blank assignments)
- [ ] reviewers assigned (human step)
- [ ] dual review completed (human step)
- [ ] consensus + final grades (human step)

## Limitations
- Not a gold standard yet; not adjudication.
- External evidence is not proof; FAERS is not causality; controls are not true negatives; malignancy flags are confounding-risk flags.
- Free external sources only; licensed sources reserved.

## Next step
- Assign two independent reviewers per candidate in adjudication_tracking_v0_1.csv and begin dual review with the form + packets; resolve per the conflict protocol. No code will set final labels.
