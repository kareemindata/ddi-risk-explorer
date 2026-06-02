# External Evidence v0 — Full Fan-Out Report (free public sources only)

openFDA FAERS + openFDA drug labels + PubMed. MedDRA/UMLS/commercial interaction DBs NOT scraped (licensed; reserved). openFDA API key used: False. Recorded for human adjudication ONLY — provisional grades, adjudication_status, candidate type, and control labels are UNCHANGED.

## Summary counts

- candidates processed: 335
- FAERS co-report evidence (co>0): 93
- FAERS PRR/ROR above signal threshold (PRR>=2): 74
- label mentions: 52
- PubMed hits: 49
- any external corroboration found: 157
- conflicts recorded: 125

## Counts by candidate type / grade

- by candidate type: {'unsupported_control': 200, 'candidate_positive_unverified': 80, 'common_control': 30, 'hard_negative_candidate': 25}
- demo_ready: 8
- by provisional grade: {'provisional_D_unsupported': 225, 'provisional_B_candidate': 78, 'not_applicable_common_control': 30, 'provisional_C_candidate': 2}

## CRITICAL: external corroboration rate by candidate type

| type | n | found_rate | faers_signal | faers_coreport | label | pubmed |
|---|---|---|---|---|---|---|
| candidate_positive_unverified | 80 | 0.65 | 0.525 | 0.562 | 0.138 | 0.162 |
| unsupported_control | 200 | 0.365 | 0.095 | 0.105 | 0.18 | 0.135 |
| hard_negative_candidate | 25 | 0.12 | 0.0 | 0.0 | 0.08 | 0.04 |
| common_control | 30 | 0.967 | 0.433 | 0.9 | 0.1 | 0.267 |
| demo_ready | 8 | 0.75 | 0.5 | 0.5 | 0.125 | 0.125 |

**Design check:** OK: positives corroborate more than unsupported controls (design discriminates).

## CRITICAL interpretation (do not skip)

- **Indication confounding:** 30 of the positives are oncology / malignancy events (cancer, lymphoma, metastasis...). A high FAERS PRR here very likely reflects SHARED INDICATION (cancer patients on chemo reporting disease progression as an 'adverse event'), NOT a drug-drug interaction. These must be DOWN-graded by adjudication despite a strong statistical signal. Example: Doxorubicin + rituximab → 'lymphoma recurrent' (PRR ~582) is co-treatment + disease, not a DDI.
- **Controls needing reclassification:** 19 of 200 'unsupported_control' candidates DO carry a FAERS PRR>=2 signal — they are NOT credible negatives and must be reviewed / reclassified before use. (This is the control-design risk the fan-out is meant to catch.)
- Net: the design discriminates IN AGGREGATE (positives 0.525 vs unsupported 0.095 FAERS-signal), but BOTH a confounding filter (for positives) and a control-purity pass (for the flagged controls) are required before adjudication.

## Examples — external evidence SUPPORTS internal signal (positives)

- CAND-0001 Phenytoin+Valproate->Radiation necrosis (co=0,prr=0.0,label=True,pm=0)
- CAND-0002 Ondansetron+Methotrexate->Medulloblastoma recurrent (co=2,prr=76.206,label=True,pm=0)
- CAND-0004 Lisinopril+Omeprazole->Biliary cancer metastatic (co=1,prr=9.161,label=False,pm=0)
- CAND-0011 Epirubicin+Fluorouracil->Non-Hodgkin's lymphoma stage I (co=0,prr=0.0,label=True,pm=0)

## Examples — internal positive looks UNSUPPORTED / possibly confounded

- CAND-0003 Amlodipine+Mirtazapine->Gastrointestinal mucosal necro (co=0,prr=0.0,label=False,pm=0)
- CAND-0005 Esomeprazole+Metoclopramide->Kidney duplex (co=0,prr=0.0,label=False,pm=0)
- CAND-0006 Albuterol+rosuvastatin->Bladder transitional cell carc (co=0,prr=0.0,label=False,pm=0)
- CAND-0007 Acetaminophen+Clonazepam->Vulval oedema (co=0,prr=0.0,label=False,pm=0)

## Examples — CONTROLS that unexpectedly have external evidence (design risk)

- UNSU-0116 Ondansetron+Methotrexate->Kidney anastomosis (co=0,prr=0.0,label=True,pm=0)
- UNSU-0117 Ondansetron+Methotrexate->Actinomycotic pulmonary infect (co=0,prr=0.0,label=True,pm=0)
- UNSU-0118 Ondansetron+Methotrexate->Tongue neoplasm benign (co=0,prr=0.0,label=True,pm=0)
- UNSU-0119 Ondansetron+Methotrexate->Benign small intestinal neopla (co=0,prr=0.0,label=True,pm=0)

## Limitations & false-positive risks

- Free sources only; licensed sources reserved.
- External signals are NOT proof and do NOT upgrade grades or change labels.
- Absence is 'no_external_corroboration_found', NOT a true negative.
- openFDA generic-name matching is imperfect (brand/generic, salts); label/PubMed keyword hits are WEAK.
- FAERS reporting bias + indication confounding can both create and hide signals.

## Next step

Human dual-reviewer adjudication using the packets + adjudication_template_v0.csv. No grade changes, no auto-adjudication, no licensed-source scraping until explicitly approved.
