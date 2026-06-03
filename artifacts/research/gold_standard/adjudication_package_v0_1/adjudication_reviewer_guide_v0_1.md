# Reviewer Guide — Serious-Rare DDI Adjudication v0.1

## Project purpose
We are building a **gold-standard evaluation set** of serious, rare drug-drug-interaction (DDI)
adverse events, to later validate a serious-rare DDI detector. Your task is to adjudicate whether
each candidate (drug pair -> serious-rare side effect) is a real DDI signal, using the evidence
packet. **This is human expert review; nothing here is auto-decided.**

## What counts as serious-rare DDI evidence
A candidate is stronger when evidence is **DDI-specific** (the COMBINATION, not either drug alone)
and **serious-rare** (severity serious/severe/fatal AND a rare/extreme frequency band). Evidence
types, strongest to weakest for causation:
1. A drug-label / SmPC interaction statement, or a published case report attributing the event to
   the combination (DDI-specific).
2. Independent disproportionality (FAERS) for the pair+event — a STATISTICAL signal.
3. Internal TWOSIDES association + RQ6 disproportionality — observational, reporting-bias prone.
4. Model serious-rare ranking — **context only, NOT evidence.**

## How to read an evidence packet
Each packet (`packets/<candidate_id>.md`) has: candidate summary; internal evidence (TWOSIDES /
RQ6 PRR-IC025 / model rank); external evidence (FAERS counts+PRR/ROR, drug-label mention+snippet,
PubMed PMIDs); representation status; model context; limitations; reviewer questions; and blank
adjudication fields. Read the whole packet before deciding.

## Interpreting each evidence source
- **TWOSIDES**: the pair was observed with the event in spontaneous reports. Observed != caused.
- **RQ6 PRR/IC025**: label-level disproportionality; a signal, not pair-causal, and reporting-bias prone.
- **FAERS (openFDA)**: independent disproportionality for the pair+event. **A statistical signal,
  NOT causality.** High PRR can be entirely indication confounding (see below).
- **PubMed / drug label keyword hits**: WEAK unless you actually read the source. A keyword match
  is not a statement of association; verify the PMID / label section before relying on it.
- **model_score / serious_rare_rank**: an UNCALIBRATED model output. **NOT evidence.** Ignore for truth.

## Why FAERS disproportionality is NOT causality
FAERS is spontaneous reports: subject to reporting bias, notoriety bias, and **indication
confounding** — e.g. two chemo drugs co-reported with "cancer progression" produce a huge PRR that
reflects the shared disease/treatment, not a DDI. A statistical signal is a reason to REVIEW, not to confirm.

## Why model_score is not evidence
The model is at the serious-rare noise floor and uncalibrated (Phase-4). It ranks candidates for
triage; it does not establish truth. Do not let it influence your adjudication.

## Why unsupported controls are NOT true negatives
"unsupported_control" means we found no internal support — NOT that the association is disproven.
Absence of a report is not absence of effect. Some controls carry external signals and are flagged
for purity review. Do not treat controls as ground-truth negatives.

## How to flag confounding (`confounding_risk`)
Set HIGH when the event is a malignancy/disease-progression term and a drug is an oncology /
supportive-care agent (shared indication), or when the apparent signal is explained by the
underlying disease or co-medication rather than the interaction. MEDIUM when plausible but unclear; LOW when unlikely.

## How to judge DDI specificity (`ddi_specificity`)
definite = evidence explicitly attributes the event to the COMBINATION; probable = combination
strongly implicated; possible = could be either-drug or interaction; unlikely = explained by
monotherapy/indication; unclear = cannot tell. Single-drug or indication explanations LOWER specificity.

## How to record uncertainty
Use `confidence` (low/medium/high) for your certainty in the decision, and `adjudication_status`
= insufficient_evidence whenever the packet does not let you decide. It is correct and expected to
return insufficient_evidence often at v0.1 — do NOT force a confirmed/unsupported call.

## Decision fields (record in the form)
adjudication_status (confirmed/probable/possible/unsupported/insufficient_evidence),
evidence_grade_final (A/B/C/D/U), confidence, ddi_specificity, confounding_risk,
evidence_sources_used, rationale, reviewer_notes, review_date. See the conflict-resolution
protocol for dual-review and consensus.
