# Metric Schema + Language Guard — Phase 3 / Gate B

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · author hand-authored.
> Schema readiness only — existing metrics are NOT recomputed here. Every FUTURE metric artifact
> (Phase 4+) must carry the fields below; every report must obey the language rules.

## Required metric-record schema (every future metric artifact)

| field | meaning | example |
|---|---|---|
| `target_semantics` | what the 0/1 matrix means | `"observed_co_report (O); 0 = unobserved, not negative"` |
| `positive_definition` | what counts as a positive | `"O_ij_l == 1"` |
| `zero_definition` | what a 0 means + how the loss/metric treated it | `"unobserved; treated as negative (mode A)"` |
| `denominator_label_count` | #labels the metric is averaged over | `10773` |
| `denominator_pair_count` | #pairs evaluated | `54040` |
| `evaluated_split` | which split | `"cold (>=1-unseen-drug inductive)"` |
| `label_universe_name` | named universe (Phase-2 denominators) | `"test_evaluable_full"` |
| `zeros_as_unobserved_or_complement` | whether 0s are unobserved or complement | `"complement (mode A)"` / `"unobserved (mode B-F)"` |

A metric artifact missing these is flagged **legacy** and may not be cited as a current result.

## Split-label rule (carry from Gate A)

`evaluated_split` for the held-out split must read **"cold (>=1-unseen-drug inductive)"**, never
"drug-disjoint" / "unseen drugs" unqualified. Strict both-unseen numbers must say
`"both-unseen subset (3,906 pairs)"`.

## Forbidden language (any Phase-3+ report)

`true negative` · `safe pair` · `no adverse event` · `clinically negative` · `probability of adverse
event` (outside a fitted calibration analysis) · `confirmed DDI` · `model predicts clinical
causality` · `drug-disjoint cold split` (unqualified).

## Preferred language

`unobserved` · `unlabelled` · `observed signal` · `co-reported signal` · `pharmacovigilance signal` ·
`weak label` · `ranking score` · `triage priority` · `observed-vs-unobserved matrix` ·
`>=1-unseen-drug inductive split`.

## Score-name rule

Model output `s_ij_l` is a **ranking score**. It may be called a **probability** ONLY inside an
explicit calibration section that fitted+validated a calibrator (isotonic/Platt) and reports ECE/Brier
with these schema fields. Top-K / enrichment statements must say they concern **observed** signals.
