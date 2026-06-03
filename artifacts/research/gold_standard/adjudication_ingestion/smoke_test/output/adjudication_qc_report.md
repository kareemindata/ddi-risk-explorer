# Adjudication Ingestion QC Report

Tooling only. No labels inferred from evidence/model. Consensus labels require EXACT human agreement on status + grade and are produced only by the (disabled) merge step.

- reviewed by reviewer_1 (valid rows): 4 (raw 4)
- reviewed by reviewer_2 (valid rows): 3 (raw 5)
- missing in reviewer_2 (only reviewer_1): 1 ['CAND-0064']
- missing in reviewer_1 (only reviewer_2): 0 []
- invalid values / incomplete rows: 3 (see adjudication_validation_errors.csv)
- candidates needing correction before merge: 2 ['CAND-0064', 'FAKE-9999']
- candidates ready for agreement analysis (both valid): 3
- candidates with EXACT status+grade agreement (mergeable, pending merge step): 1
- candidates routed to consensus_queue: 2

## Senior/third reviewer

- senior form provided: False

## Guardrails
- No final labels written. Disagreements/insufficient -> consensus_queue. merge_consensus_labels() is disabled until QC passes + decisions exist.
