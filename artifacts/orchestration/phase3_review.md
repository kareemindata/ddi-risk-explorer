# Phase 3 Gate Review — Split & Leakage (Gate A) + Observation Model / Weak-Labels (Gate B)

> Provenance: 2026-06-26 · branch `refactor/risk-stratified-progressive-transfer` · parent commit
> `fa2b35a` · squads emulated. Computed from committed data + code reads; verified by
> `tests/test_phase3_splits.py` (11 passed). **No training, no paper edit, no architecture change,
> no artifact deleted/overwritten, no new performance claim.** Carries the Phase-2.5 premise
> (771 = serious_rare_test_evaluable; 964 = Decagon; disjoint).

## 1. Executive summary

- **Verified:** the held-out split is **pair-disjoint** (canonical train/test pair overlap = 0,
  reversed = 0, no duplicate/self pairs) and **reproducible**; bands use **train-only** frequency (no
  test-freq leakage); held-out drug IDs are **random/untrained** (noise, not leakage); the target is an
  **observed-signal (O)** matrix where **98.4% of entries are UNOBSERVED**, not negatives; no
  outcome-derived feature enters training.
- **Found (the real result):** the split is **NOT drug-disjoint** — train/test drug overlap = **1,217**.
  It is a **">=1-unseen-drug" inductive split**: only **3,906 / 54,040** test pairs (7.2%) are strictly
  both-unseen; **92.8%** pair an unseen drug with a **seen** one whose ID embedding is trained →
  **cold-score optimism**. And all losses treat **unobserved = negative** (a PU assumption).
- **Fixed (framing/config, not results):** canonical observation model (O / Y\* / s), feature & split
  lineage, ID-ablation + loss-sensitivity plans, metric schema + language guard, 11 regression tests.
- **Still blocked:** the **cold-drug generalization CLAIM** (until the both-unseen subset + OOV/no-ID
  ablations run in Phase 5). Modeling *infrastructure* (Phase 4 baselines/metrics) is **not** blocked.

## 2. Gate A — split integrity

| check | value | status |
|---|---:|:--:|
| canonical pair overlap train/test | 0 | PASS |
| reversed-pair overlap | 0 | PASS |
| duplicate pair_id / canonical / self-pairs | 0 / 0 / 0 | PASS |
| **drug overlap train/test** | **1,217** | **FAIL strict (==0)** |
| held-out (test-only) drugs | 292 | — |
| test pairs both-unseen / one-unseen / zero-unseen | 3,906 / 50,134 / 0 | semi-cold |
| valid∩train drugs | 1,208 / 1,408 (86%) | model-selection mismatch (NOT leakage; pair-disjoint) |

**Gate A: NEEDS WORK** — pair-disjoint & reproducible, not drug-disjoint. The early-stopping `valid`
set is ~86% seen drugs while test is semi-cold (distribution mismatch; neutral-to-pessimistic, not
leakage). Artifacts: `splits/split_integrity_report.md`, `split_overlap_counts.csv`,
`rxnorm_id_leakage_report.md`, `feature_leakage_audit.csv`, `split_artifact_lineage.json`.

## 3. RxNorm-ID / feature leakage

Current: ID vocab = all 1,916 drugs; held-out rows allocated but **untrained** (no gradient → random
at test). **Risk = MEDIUM (optimism via seen partner in 92.8% of test pairs), not classic leakage.**
Required before any cold claim (config-only, Phase 5): `no_id`, `oov_id`, `strict_both_unseen_eval`
(3,906 pairs), `product_type_only`. Feature audit: 7 allowed inputs, **1 conditional (RxNorm-ID)**,
3 forbidden eval-only (test/valid freq, is_signal); **no outcome-derived feature enters training**.

## 4. Gate B — observation model / weak-labels

- **Zeros today:** all five losses (BCE/wBCE/focal/ASL/DB) treat O=0 as **negative**; no confirmed
  negatives exist; AUPRC scores retrieval of **observed co-reports**, not Y\*.
- **Canonical semantics (now enforced):** O (observed) / Y\* (latent, unavailable) / s (ranking
  score). **Unobserved ≠ safe/negative.** The serious-rare noise-floor result is a **signal-ranking**
  result (an even weaker claim than clinical prediction).
- **Forbidden:** true negative · safe pair · no adverse event · clinically negative · probability of
  adverse event (outside calibration) · confirmed DDI · model predicts clinical causality ·
  "drug-disjoint cold split" (unqualified). **Gate B: PASS (framing + configs ready).**

## 5. Sensitivity paths prepared (NOT run)

`weak_labels/loss_sensitivity_plan.md` + runnable `pu_sensitivity_config.json` with 6 modes, each
naming `unobserved_treatment`: A full-negative (current) · **B downweighted** · C sampled · D PU/nnPU
(unreliable on serious-rare) · **E ranking (pos vs sampled-unobserved)** · F prior-corrected ranking.
Phase-5 minimum = **B + E**. Plus the 5 model-side ID-ablation arms.

## 6. Tests / checks

`tests/test_phase3_splits.py` — **11 / 11 pass** (drug-overlap regression, pair-disjoint, reversed=0,
band-from-train-only, ID classified, lineage present + no outcome-feature-as-input, zero semantics
documented, metric schema has target_semantics, PU config names unobserved treatment, no unguarded
"true negative", no unqualified "probability"). Untested (by design): the deferred training-side
sensitivity runs and the strict-subset metric.

## 7. Files created

Scripts: `phase3_split_audit.py`, `phase3_feature_lineage.py`; test `test_phase3_splits.py`.
Artifacts — `splits/`: split_integrity_report.md, split_overlap_counts.csv, rxnorm_id_leakage_report.md,
feature_leakage_audit.csv, split_artifact_lineage.json. `weak_labels/`: current_target_semantics_audit.md,
observation_model.md, loss_sensitivity_plan.md, pu_sensitivity_config.json, metric_language_guard.md.
Orchestration: this file + `status.json`. **No existing artifact modified/deleted.**

## 8. Hardest-reviewer board (Phase-3 roles)

| reviewer | verdict | top rejection risk | Phase 4? | must stay forbidden |
|---|:--:|---|:--:|---|
| Clinical pharmacologist | NEEDS WORK | "cold/unseen" oversells a 92.8%-seen-partner split | yes (infra) | "safe", "no adverse event" |
| Pharmacovigilance scientist | PASS (Gate B) | reading O=0 as absence of risk | yes | "true negative" |
| Pharmacoepidemiologist | NEEDS WORK | reporting-bias confound in O; valid/test mismatch | yes | causal language |
| Biostatistician | NEEDS WORK | both-unseen subset underpowered (esp. serious-rare) | yes | superiority from underpowered subset |
| Long-tailed ML reviewer | PASS | none blocking; bands train-only verified | yes | — |
| Leakage auditor | NEEDS WORK | drug overlap 1,217; needs OOV/no-ID ablation | conditional | "drug-disjoint" unqualified |
| Weak-supervision reviewer | PASS | unobserved-as-negative not yet stress-tested | yes | "probability" w/o calibration |
| Reproducibility auditor | PASS | valid_freq not in a full ledger (Phase 2 F5) | yes | — |
| Software engineer | PASS | id_vocab all-drugs by design; documented | yes | — |
| Paper-claims auditor | NEEDS WORK | §III "cold-drug (unseen)" label + scheme-mix (Phase 8) | yes | unqualified "cold generalization" |

## 9. Gate verdict

**Phase 3 = NEEDS WORK** (Gate A drug-disjointness fails the strict condition; Gate B framing PASS).
This is a **disclosure/claims gate, not a correctness failure** — nothing is leaked at the pair level.

**Phase 4 = ALLOWED as infrastructure** (baselines + metric schema on the same split), **conditioned
on:** (i) every metric carries the `metric_language_guard` fields incl. `evaluated_split =
"cold (>=1-unseen-drug inductive)"`; (ii) NO "cold-drug generalization / drug-disjoint" claim is
emitted until the Phase-5 both-unseen-subset + OOV/no-ID ablations run; (iii) observation-model
language is obeyed (O / Y\* / s). The cold-generalization **claim** remains blocked.
