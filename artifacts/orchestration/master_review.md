# Master Review — Supreme Orchestrator

> **Provenance.** Date: 2026-06-26 · Branch: `refactor/risk-stratified-progressive-transfer`
> · Parent commit: `b26c8ad` · Author: hand-authored this session (no agents spawned; squads are
> emulated as work packages). · **Scope of THIS pass: FIRST ACTIONS only** — inventory, identify
> entry/eval/data/paper scripts, identify existing artifacts/metrics, create orchestration files,
> produce `repo_map.md` + this file, then **STOP and report the dependency graph**. No paper
> rewrite, no training, no scientific code change, no artifact deletion.

> **Discipline rule (enforced).** This is a *registry*, not a result. There are **no PASS/FAIL**
> verdicts anywhere below and **no stub files** for the ~18 squad outputs — those are listed as
> `pending` in `status.json`. Every checklist item is `not-yet-assessed`. Claiming a squad
> "done" without its artifact would violate the project's own rule #9 / non-negotiable.

---

## 1. Direction (owned)

**"Risk-Stratified Progressive Transfer for No-Drop Serious-Rare DDI Signal Triage."**
Heterogeneous per-stratum architectures; knowledge transfer high-signal→low-signal strata via
**compatible weight init OR adapters OR distillation OR frozen-feature reuse OR previous-stratum
logits** — *direct weight copy only when tensor shape AND semantic role match; otherwise knowledge
transfer, never fake parameter copying.* This is **pharmacovigilance signal triage / audit /
benchmark**, NOT a clinical DDI detector. Scores are ranking signals unless calibrated + validated.

## 2. Phase plan & dependency graph (the gate order)

```
Phase 0  Safety setup ............ branch + snapshot + orchestration dir          [THIS PASS]
   |
Phase 1  Repo & artifact audit ... Squad 1 (Cartography)                          [DONE: initial]
   |        gate: repo_map + repo_graph exist  ->  reported
   v
Phase 2  Data / denominator / universe / layers ... Squads 2, 3, 8                 [PASS w/ 1 open item]
   |        gate: every denominator named; product strata defined; 1 band/label;
   |              absent kept separate.  -> phase2_review.md; tests 11/11.   <=== WE ARE HERE
   |        open item: full-universe valid_freq not reproducible (-> Squad 6).
   v
Phase 3  Leakage & observation model ............. Squads 6, 5
   |        gate: cold split drug-disjoint + ID-leakage audited; unobserved != negative
   v
Phase 4  Baselines & metrics ..................... Squads 10, 12  (+ 11 losses)
   |        gate: dumb + PV baselines exist; every metric carries denominator
   v
Phase 5  Progressive-transfer refactor ........... Squad 9  (+ 7 representation)
   |        gate: scratch-vs-transfer + negative-transfer evidence; bias-leak guard PASS
   v
Phase 6  Repeated cold-split/seed evaluation ..... Squads 12, 16
   |        gate: paired CIs; superiority only if CI excludes 0
   v
Phase 7  Calibration / triage + external evidence . Squads 13, 14, 4
   |        gate: scores not called probabilities unless calibrated; no circular validation
   v
Phase 8  Paper rewrite ........................... Squad 18  (+ 15 benchmark)
   |        gate: every claim -> artifact (claim_audit_table)
   v
Phase 9  Hardest Reviewer simulation ............. Reviewer Board (10 roles)
            gate: top-20 rejection risks + remaining blockers + cannot-claim-yet list
```

Pipeline (artifact) dependency graph: see `repo_graph.json` (edges **inferred, not code-verified**).

## 3. Squad roster — 18 squads (status: all `pending`, see `status.json`)

| # | Squad | Phase | Primary output artifact (to be created by the squad, not pre-stubbed) |
|---:|---|:--:|---|
| 1 | Repository Cartography | 1 | `repo_map.md`, `repo_graph.json` — **initial pass exists this session** |
| 2 | Data Provenance & Denominator | 2 | `denominators/denominator_table.csv`, `denominator_report.md` |
| 3 | Clinical Product Universe | 2 | `product_universe/product_type_counts.csv`, `representation_quality_report.md` |
| 4 | Medical Validity & Safety Semantics | 2/7 | `medical_validity/clinical_validity_threats.md` |
| 5 | Positive-Unlabeled / Weak-Label | 3 | `weak_labels/observation_model.md`, `pu_sensitivity_config.json` |
| 6 | Split & Leakage | 3 | `splits/split_integrity_report.md`, `rxnorm_id_leakage_report.md` |
| 7 | Representation & Encoder | 5 | pair-type flags + modality-flag audit (into transfer design) |
| 8 | Layer Definition | 2 | `layers/layer_index.csv`, `layer_definition_report.md` |
| 9 | Risk-Stratified Progressive Transfer | 5 | `progressive_transfer/transfer_design.md`, `transfer_ablation_results.csv`, `bias_leak_guard.json` |
| 10 | Model Baselines | 4 | `baselines/baseline_results.csv`, `baseline_report.md` |
| 11 | Losses & Optimization | 4 | `losses/loss_comparison_report.md` |
| 12 | Evaluation Metrics | 4/6 | `evaluation/metrics_schema.json`, `evaluation_report.md` |
| 13 | Calibration & Triage | 7 | `calibration/calibration_report.md`, `triage_enrichment.csv` |
| 14 | External Evidence & Corroboration | 7 | `external_evidence/evidence_schema.json`, `corroboration_report.md` |
| 15 | Prior Work & Benchmark | 8 | `benchmarks/benchmark_comparison_report.md` |
| 16 | Statistical Rigor | 6 | `statistics/statistical_rigor_report.md` |
| 17 | Code Quality & Testing | all | `tests/test_report.md` + new tests |
| 18 | Paper Rewrite | 8 | `paper_rewrite_plan.md`, `revised_abstract.md`, `revised_contributions.md`, `claim_audit_table.md` |

## 4. Hardest Reviewer Board (10) — to run at each major handoff

Clinical pharmacologist · Drug-safety/PV expert · Pharmacoepidemiologist · Biostatistician ·
Long-tailed-ML reviewer · GNN/representation reviewer · Data-leakage auditor · Reproducibility
auditor · Software-engineering reviewer · Paper-narrative reviewer.
Each emits PASS/FAIL/NEEDS-WORK + blocking/non-blocking + files affected + required correction.
**No reviewer has run yet** — board output lands in `hardest_reviewer_report.md` at Phase 9.

## 5. Non-negotiables — compliance checklist (all `not-yet-assessed`)

> Status legend used later: ✅ verified-compliant · ⚠️ at-risk · ❌ violated · ⬜ not-yet-assessed.
> **Right now every row is ⬜.** No assessment has been performed in FIRST ACTIONS.

**Medical (12):** ⬜ keep vaccines/biologics/electrolytes/FDC/unresolved · ⬜ no fake graphs for
non-small-molecules · ⬜ graph-only not "clinically complete" · ⬜ FAERS≠causality · ⬜ unobserved≠true
negative · ⬜ scores≠clinical probabilities unless calibrated · ⬜ no deployment-readiness claim ·
⬜ keyword-severity≠gold seriousness · ⬜ openFDA≠independent validation (bias caveat) · ⬜ malignancy/
indication confounding surfaced · ⬜ missing clinical covariates acknowledged · ⬜ no prescribing advice.

**Technical (16):** ⬜ direct weight transfer only when compatible · ⬜ adapters/distillation/reuse
when arch differs · ⬜ no bias copy common→rare · ⬜ bias-leak guard runs · ⬜ every metric carries
denominator · ⬜ absent labels separate · ⬜ cold split drug-disjoint · ⬜ RxNorm-ID OOV/leak audited ·
⬜ dumb baselines compared · ⬜ paired CIs · ⬜ no superiority if CI⊇0 · ⬜ full vs graph universe kept
separate · ⬜ graph-only is ablation · ⬜ no silent filtering · ⬜ no artifact overwrite w/o provenance ·
⬜ every artifact carries config+date+commit+script.

**Logical (7):** ⬜ claim is not "we solved serious-rare DDI" · ⬜ real claim = filtering hides the
tail; no-drop exposes difficulty; transfer = auditable ranking, superiority must be earned ·
⬜ negatives reported · ⬜ baseline-beats-deep reported · ⬜ serious-rare-unresolved is the honest
central result · ⬜ frequent-label scores don't imply tail success · ⬜ sparkle via precision.

## 6. Top open findings carried into Phase 2 (recorded, NOT acted on)

1. **Layer/denominator scheme conflict** (config.py 5-band vs label_layers 4-stratum) AND the
   shipped `paper_ieee` mixes them (Fig.2 = 4-stratum, §III = 5-band + "771", Fig.7 = 5 bands).
   Four serious-rare-adjacent denominators coexist (12,725 / 10,773 / 1,195 / 771) with no naming
   table. → Squads 2 & 8. *This is the spine of the whole task.* (Details: `repo_map.md` §5.)
2. **Three paper sources**, two of them parallel long-tail manuscripts that may have drifted
   (`paper/ddi_tail_paper.tex` 2026-06-22 vs `…/paper_ieee_dont_drop_the_tail.md` 2026-06-25).
   Canonical-for-new-direction **undecided**. → Squad 18. (`repo_map.md` §6.)
3. **Candidate duplicate/stale scripts** (multiseed pair; train/eval trio) — suspicions only,
   none confirmed. → Cartography follow-up. (`repo_graph.json`.)
4. **Existing layered framework already implements a precursor** of the new direction
   (`configs/layered_ddi.yaml`: strata + per-layer ASL + transfer arms A–F + lift gate). The
   refactor extends, not replaces — must preserve provenance. → Squad 9.

## 7. Baseline snapshot (drift guard)

Current headline numbers + paper claims captured in `snapshot_baseline.md` (Phase-0 requirement),
sourced from already-read committed artifacts (`rq5_multiseed_pairwise.csv`, `rq5_full_metrics.json`,
`label_layer_summary.json`). To be **re-verified** by the Evaluation/Statistical squads, not trusted
blindly.

## 8. What this pass deliberately did NOT do

No paper rewrite · no training/finetune · no expensive runs · no artifact deleted/overwritten · no
PASS/FAIL issued · no squad executed beyond Cartography's initial pass · no reconciliation of the
denominator/layer conflict. **Next gate:** report the dependency graph and await go-ahead before
Phase 2.
