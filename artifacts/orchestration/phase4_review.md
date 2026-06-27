# Phase 4 Gate Review — Evaluation Infrastructure (metrics / baselines / losses / claims)

> Provenance: 2026-06-26 · branch `refactor/risk-stratified-progressive-transfer` · parent `44fe9cd` ·
> squads emulated. Tests `test_phase4_infra.py` 15/15 (50/50 all phases). **No deep training, no paper
> edit, no architecture change, no artifact deleted/overwritten, no deep-model performance claim.**
> Carries the 8 strict-cold facts (strict primary; repeated mean±CI; semi-cold secondary).

## Verdict: PASS — strict cold is now usable as the PRIMARY benchmark infrastructure. Phase 5 allowed.

## 1. Executive summary
Built the full evaluation scaffold so no future result can be misread: a 30-field metric schema
(5 required), a repeated strict-cold reporting standard, brutal baselines (run), a loss-assumption
audit, a benchmark claim matrix, and a legacy relabeling plan. The standout empirical result:
**strict cold neutralizes the reporting-popularity confound** (train-only popularity = the no-skill
floor), while semi-cold does not (≈8× floor) — a numeric argument for strict cold as primary.
**Phase 5 (deep training) is permitted**; cold-generalization *claims* remain gated on the ID
ablations + multi-split CIs.

## 2. Metrics infrastructure
`metrics_schema.json` (30 fields; required: split_id, evaluated_split, target_semantics,
denominator_label_count, denominator_pair_count). `metric_artifact_audit.csv`: **10/10 legacy**,
each flagged with inferred `evaluated_split`, none relabeled strict. Reporting standard + protocol
(`repeated_strict_cold_*`). Enforcement: tests 1–7.

## 3. Baselines (run; no training)
No-skill floor over **12 strict splits**: serious_rare macro-AP **0.000352** [0.0003, 0.0004], common
0.0417, overall 0.0249. **Train-only drug-popularity = the floor on strict cold** (frac beating
floor = 0.000 — unseen drugs have 0 train report-degree). **Semi-cold = 8× floor** (frac 0.923,
seen-partner leak). Leaky full-universe popularity (0.135) is **audit-only**. graph-availability ≈
floor (clean null). Leakage status labelled per baseline; outcome-derived ones marked
evidence/audit-only. (`baseline_results.csv`, `baseline_semantics_report.md`.)

## 4. Loss / objective audit
5 implemented losses audited — **all treat the 98.4% unobserved as negatives** (ASL least-bad). 6
sensitivity modes prepared (config-only), each naming `unobserved_treatment`. Phase-5 minimum = 10
experiments incl. downweighted/sampled/ranking + no-ID/OOV-ID ablations + repeated strict-cold.
(`loss_catalog.md`, `loss_assumption_table.csv`, `loss_sensitivity_configs.json`.)

## 5. Benchmark claim matrix
`benchmark_claim_matrix.md` + `allowed_forbidden_claims.csv`: strict-cold may support drug-disjoint
inductive / both-unseen / harder no-drop / serious-rare observed-signal triage; **cannot** support
clinical causality / validated detector / calibrated probability / serious-rare superiority without
multi-split CI. Semi-cold = "≥1-unseen-drug" only. Warm = frequent-balanced sanity (≠ strict cold).

## 6. Legacy relabeling plan
`legacy_relabeling_plan.md` + `legacy_metric_migration_plan.md`: every old "cold" artifact/paper-text
→ "≥1-unseen-drug inductive"; 771 (semi-cold) always qualified vs 478 (strict); scheme-mix figures →
regenerate (Phase 8). **No old artifact deleted or silently corrected.**

## 7. Tests / checks
`test_phase4_infra.py` 15/15 (covers the 18 required checks: schema-required fields, strict enum,
repeated split-ids, baseline schema conformance, loss configs name unobserved treatment, no
"true negative", claim matrix + legacy plan exist, old split never strict, no clinical-probability /
causal claim). Untested by design: the deferred deep-model runs.

## 8. Files created
`scripts/phase4_baselines.py`, `phase4_metric_audit.py`; `tests/test_phase4_infra.py`;
`evaluation/` (metrics_schema.json, metric_artifact_audit.csv, evaluation_semantics_report.md,
legacy_metric_migration_plan.md, repeated_strict_cold_reporting_standard.md,
repeated_strict_cold_protocol.md, benchmark_claim_matrix.md, allowed_forbidden_claims.csv,
legacy_relabeling_plan.md); `baselines/` (baseline_results.csv, _repeated_floor.json,
baseline_catalog.md, baseline_semantics_report.md, baseline_implementation_plan.md,
repeated_strict_cold_baseline_summary.md); `losses/` (loss_catalog.md, loss_assumption_table.csv,
loss_sensitivity_configs.json, loss_phase5_minimum_experiments.md); this file + status.json.

## 9. Hardest-reviewer board (Phase-4 roles)

| reviewer | verdict | top rejection risk | Phase 5? | strict cold usable as primary infra? |
|---|:--:|---|:--:|:--:|
| Clinical pharmacologist | PASS | claims drift to clinical | yes | yes |
| Pharmacovigilance scientist | PASS | popularity/reporting confound (now quantified) | yes | yes |
| Pharmacoepidemiologist | NEEDS WORK | single dataset/release; no temporal split | yes | yes |
| Biostatistician | PASS | serious-rare AP noisy (few positives) | yes | yes (with mean±CI) |
| Long-tailed ML reviewer | PASS | none blocking | yes | yes |
| Leakage auditor | PASS | fixed the leaky popularity feature | yes | yes |
| Weak-supervision reviewer | PASS | unobserved-as-negative untested (Phase 5) | yes | yes |
| Baseline reviewer | PASS | repeated train-only popularity not yet over 12 | yes | yes |
| Reproducibility auditor | PASS | valid_freq full ledger (F5) | yes | yes |
| Paper-claims auditor | NEEDS WORK | old paper still says "cold"/scheme-mix (Phase 8) | yes | yes |

## 10. Hardest-reviewer notes — top 10 remaining rejection risks
1. Single dataset / TWOSIDES release; no temporal or cross-dataset split. 2. Serious-rare AP is a
noisy mean of few-positive APs (report median + frac). 3. Repeated train-only popularity over 12
splits still pending (Phase 5). 4. Deep model must beat popularity, not just floor — unproven until
Phase 5. 5. Observation model: O≠Y\* (results are observed-signal triage). 6. 74% default-fallback
severity (F6) underlies serious_rare. 7. valid_freq full ledger (F5). 8. OOV/no-ID ablations owed
(F8). 9. Paper text/figures still legacy (Phase 8). 10. 45% pairs withheld in strict (coverage cost).

## Gate verdict
**PASS.** Strict cold is now the **primary benchmark infrastructure**. **Phase 5 (deep training,
risk-stratified progressive transfer + loss/ID sensitivity) is ALLOWED**, conditioned on: the
Phase-4A schema on every metric; repeated strict-cold mean±CI; beating the no-skill floor AND
train-only popularity on serious-rare; ID ablations before any cold-generalization claim;
observation-model language throughout.
