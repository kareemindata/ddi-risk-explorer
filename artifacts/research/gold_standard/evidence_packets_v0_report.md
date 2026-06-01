# Evidence Packets v0 — Summary (INTERNAL; NOT a gold standard)

Generated **335** internal evidence packets (one JSON per candidate) + **8** demo-ready Markdown packets + an index + an adjudication template. Packaging only: no modeling, no adjudication, no grade changes, no external evidence.

- packets: `evidence_packets_v0/` (335 JSON)
- demo packets: `demo_evidence_packets_v0/` (8 MD)
- index: `evidence_packet_index_v0.csv` (with recommended_review_order)
- template: `adjudication_template_v0.csv` (+ ALLOWED_VALUES.json)

## Counts

- by candidate type: {'unsupported_control': 200, 'candidate_positive_unverified': 80, 'common_control': 30, 'hard_negative_candidate': 25}
- by provisional grade: {'provisional_D_unsupported': 225, 'provisional_B_candidate': 78, 'not_applicable_common_control': 30, 'provisional_C_candidate': 2}
- by priority bucket: {'high': 161, 'low': 109, 'medium': 65}
- by representation category: {'graph': 231, 'non_graph': 93, 'recovered': 7, 'component': 4}

## Demo-ready packets

- CAND-0075: Calcium Gluconate + levothyroxine → Chondrosarcoma (severe/rare, provisional_B_candidate)
- CAND-0072: Amlodipine + Vitamin D → Follicle centre lymphoma, follicular grade I, II, III (severe/rare, provisional_B_candidate)
- CAND-0073: Vitamin D + levothyroxine → Subclavian artery thrombosis (serious/rare, provisional_B_candidate)
- CAND-0019: Aspirin + Omeprazole → Myocardial strain (serious/rare, provisional_B_candidate)
- CAND-0064: Spironolactone + Potassium Chloride → Upper respiratory fungal infection (serious/rare, provisional_B_candidate)
- CAND-0014: Teriparatide + Vitamin D → Endometrial cancer metastatic (severe/rare, provisional_B_candidate)
- CAND-0063: Vitamin D + Calcium → Pulmonary pain (serious/rare, provisional_B_candidate)
- CAND-0057: Calcium + Methotrexate → Acute pulmonary histoplasmosis (serious/rare, provisional_B_candidate)

## Recommended review order (logic)

Order prioritizes: provisional_B → demo-ready → serious/severe/fatal + EXTREME → RQ6-supported → high Phase-4 priority → representation-diverse. First 10 in `evidence_packet_index_v0.csv`:

1. CAND-0075 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
2. CAND-0072 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
3. CAND-0073 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
4. CAND-0019 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
5. CAND-0064 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
6. CAND-0014 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
7. CAND-0063 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
8. CAND-0057 (candidate_positive_unverified, provisional_B_candidate, rare, rq6=True)
9. CAND-0061 (candidate_positive_unverified, provisional_B_candidate, extreme, rq6=True)
10. CAND-0028 (candidate_positive_unverified, provisional_B_candidate, extreme, rq6=True)

## Limitations (explicit)

- **Internal evidence only**; no external corroboration yet.
- **No expert adjudication** yet (all `not_adjudicated`; grades provisional).
- **Unsupported controls are NOT true negatives** (absence of report != true absence).
- **Model score is NOT evidence** — uncalibrated prioritization context only.
- ROR is null (not computed).

## Next step

Manual / external review using the packets + adjudication template (dual reviewers per the spec). No external scraping until explicitly approved.
