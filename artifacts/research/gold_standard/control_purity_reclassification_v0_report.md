# Control-Purity Reclassification v0

## Guardrails
- This is NOT adjudication. NOT a gold standard yet.
- External evidence is NOT proof; FAERS disproportionality is NOT causality.
- Unsupported controls are NOT true negatives.
- Malignancy flags are CONFOUNDING-RISK flags, not falsification.
- No candidate deleted, none upgraded to confirmed/probable by code. Human/expert review still required.

- 19 of 200 unsupported_control candidates carry an external FAERS PRR>=2 signal -> NOT clean controls.

## Recommended buckets

{'move_to_uncertain_control': 18, 'move_to_candidate_for_adjudication': 1}

## All reclassified

- UNSU-0139 | Prednisone+Doxorubicin -> Ovarian epithelial cancer metastatic | PRR 36.544 | move_to_uncertain_control
- UNSU-0141 | Calcium+Methotrexate -> Small intestine adenocarcinoma | PRR 3.688 | move_to_uncertain_control
- UNSU-0150 | Calcium+Methotrexate -> Thrombosed varicose vein | PRR 12.466 | move_to_uncertain_control
- UNSU-0152 | Calcium Chloride+Sodium Chloride -> Hepatitis A virus test positive | PRR 5.586 | move_to_uncertain_control
- UNSU-0154 | Calcium Chloride+Sodium Chloride -> Endocrine neoplasm | PRR 4.275 | move_to_uncertain_control
- UNSU-0160 | Calcium Chloride+Sodium Chloride -> Hepatitis B virus test | PRR 2.205 | move_to_uncertain_control
- UNSU-0182 | levothyroxine+gabapentin -> Testicular oedema | PRR 6.413 | move_to_uncertain_control
- UNSU-0190 | Aspirin+Alendronate -> Chemical burn of respiratory tract | PRR 26.884 | move_to_uncertain_control
- UNSU-0192 | Aspirin+Alendronate -> Cardiac valve sclerosis | PRR 28.805 | move_to_uncertain_control
- UNSU-0193 | Aspirin+Alendronate -> Lung carcinoma cell type unspecified stage I | PRR 2.127 | move_to_uncertain_control
- UNSU-0198 | Aspirin+Alendronate -> Tendon necrosis | PRR 84.014 | move_to_uncertain_control
- UNSU-0214 | Prednisone+rituximab -> Endocrine neoplasm malignant | PRR 9.895 | move_to_uncertain_control
- UNSU-0215 | Prednisone+rituximab -> Pineal neoplasm | PRR 8.731 | move_to_uncertain_control
- UNSU-0217 | Prednisone+rituximab -> Pulmonary arterial pressure | PRR 2.089 | move_to_candidate_for_adjudication
- UNSU-0221 | Prednisone+rituximab -> Septic phlebitis | PRR 26.985 | move_to_uncertain_control
- UNSU-0248 | Tacrolimus+mycophenolate mofetil -> Bladder adenocarcinoma stage unspecified | PRR 15.686 | move_to_uncertain_control
- UNSU-0253 | Tacrolimus+mycophenolate mofetil -> Germ cell cancer metastatic | PRR 18.099 | move_to_uncertain_control
- UNSU-0255 | Tacrolimus+mycophenolate mofetil -> Acral lentiginous melanoma | PRR 13.84 | move_to_uncertain_control
- UNSU-0273 | Doxorubicin+Vincristine -> Cervix carcinoma recurrent | PRR 11.075 | move_to_uncertain_control