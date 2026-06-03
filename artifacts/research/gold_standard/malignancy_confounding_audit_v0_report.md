# Malignancy / Indication-Confounding Audit v0 (positives)

## Guardrails
- This is NOT adjudication. NOT a gold standard yet.
- External evidence is NOT proof; FAERS disproportionality is NOT causality.
- Unsupported controls are NOT true negatives.
- Malignancy flags are CONFOUNDING-RISK flags, not falsification.
- No candidate deleted, none upgraded to confirmed/probable by code. Human/expert review still required.

- positives: 80 | flagged confounding: 30 | kept clean: 31

## Recommendation counts

{'keep_for_adjudication': 31, 'keep_but_flag_confounding': 20, 'move_to_uncertain_review_bucket': 18, 'deprioritize_for_v0_positive_set': 11}

## Top flagged (malignancy + FAERS signal -> likely confounded, NOT falsified)

- CAND-0002 | Ondansetron | Methotrexate | Medulloblastoma recurrent | 76.206 | keep_but_flag_confounding
- CAND-0004 | Lisinopril | Omeprazole | Biliary cancer metastatic | 9.161 | keep_but_flag_confounding
- CAND-0022 | Cyclophosphamide | Doxorubicin | Erythroleukaemia | 4.699 | keep_but_flag_confounding
- CAND-0028 | pegfilgrastim | Prednisone | T-cell lymphoma recurrent | 135.6 | keep_but_flag_confounding
- CAND-0029 | prednisolone | Cyclophosphamide | Lymphomatoid papulosis | 3.201 | keep_but_flag_confounding
- CAND-0030 | Omeprazole | Alprazolam | Malignant neoplasm of spinal cord | 11.024 | keep_but_flag_confounding
- CAND-0034 | Furosemide | Folic Acid | Calcification metastatic | 20.116 | keep_but_flag_confounding
- CAND-0040 | lenalidomide | levothyroxine | Invasive lobular breast carcinoma | 4.211 | keep_but_flag_confounding
- CAND-0045 | Acetaminophen | levothyroxine | Germ cell cancer | 2.407 | keep_but_flag_confounding
- CAND-0049 | Metformin | Escitalopram | Lung adenocarcinoma stage II | 70.744 | keep_but_flag_confounding