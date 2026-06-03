# Adjudication Conflict-Resolution Protocol v0.1

## Reviewers
- **Two independent reviewers** per candidate (blinded to each other and to model_score where feasible),
  recorded as `assigned_reviewer_1` / `assigned_reviewer_2` in `adjudication_tracking_v0_1.csv`.
- A **third reviewer / senior adjudicator** resolves disagreements.

## Agreement
- If both reviewers give the SAME `adjudication_status` (and compatible `evidence_grade_final`),
  that is the **consensus_status** (agreement_status = agree). Record final_grade from the agreed grade.

## Disagreement
- If statuses differ (e.g. probable vs unsupported), set agreement_status = disagree and
  needs_third_review = yes. The senior adjudicator reviews both rationales + the packet and sets the
  **consensus_status** + final_grade, recording a resolution note. Adjacent grades (e.g. B vs C) may
  be reconciled by discussion; non-adjacent (confirmed vs unsupported) always escalate.

## Insufficient evidence
- If either reviewer marks insufficient_evidence and the other is not "confirmed", the consensus is
  **insufficient_evidence** (the candidate stays unadjudicated/U, NOT unsupported). It may be
  re-queued if external evidence is later added (licensed sources / expert input).

## Consensus label + grade
- consensus_status in {confirmed, probable, possible, unsupported, insufficient_evidence};
  final_grade in {A, B, C, D, U}. Positives become gold-standard only at confirmed/probable + grade A/B.

## Versioning
- Each decision carries reviewer ids + review_date + review_round. Decisions are APPEND-ONLY:
  a re-review creates review_round = n+1; prior rounds are retained (audit trail). No decision is
  overwritten; the provisional v0 grades are never edited.
