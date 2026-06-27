# Legacy Artifact Relabeling Plan (Phase 4F)

> Provenance: 2026-06-26. **Do not modify old artifacts yet.** This is the migration plan only. No
> old result deleted; no silent correction; every old result gets a future relabeling instruction;
> strict-cold artifacts remain separate.

## 1. Artifacts that call the old split "cold" (must become "≥1-unseen-drug inductive")
- `metrics/results_cold.json`, `results_ms_cold_*` · `rq5/rq5_full_metrics.json` ·
  `rq5/rq5_multiseed_*` · `rq5/rq5_stage3*` · `rq5_full_label_coverage.csv` (D/eval columns) ·
  `metrics/calibration_cold.json` · `product_eval/`.
- Instruction: relabel `evaluated_split = semi_cold_at_least_one_unseen_pair_disjoint`; never strict.

## 2. Paper text that says "hard cold-drug split" / "unseen drugs"
- `artifacts/research/reports/paper_ieee_dont_drop_the_tail.md` §III, §V, abstract; the generated
  `paper_ieee.{tex,html,pdf}`; `paper/ddi_tail_paper.tex`; the Arabic explainer; figures Fig.3 (split)
  + captions.
- Instruction (Phase 8): relabel as "≥1-unseen-drug inductive (semi-cold)"; introduce the **strict
  drug-disjoint cold** split as the new primary; add the Phase-2.5 disjointness footnote (771≠964).

## 3. Metric files missing split semantics
- All 10 in `metric_artifact_audit.csv` (`legacy_pre_schema`). Instruction: attach schema fields on
  citation; do not edit in place.

## 4. Figures/tables mixing old layer definitions
- `paper_ieee` Fig. 2 (4-stratum counts incl. 1,195) vs §III (5-band) vs Fig. 7 (5 bands);
  `thesis_companion_full.md` arm tables. Instruction (Phase 8): regenerate from Phase-2 canonical
  schema + Phase-3.5 strict bands; never mix.

## 5. Places where 771 (semi-cold serious-rare) may be confused with 478 (strict serious-rare)
- `paper_ieee` §III/§VI-A (771), denominator/snapshot docs. Instruction: always qualify "771
  (semi-cold bands)" vs "478 (strict bands)"; state they are **not comparable** (bands recomputed).

## 6. Old results usable only as legacy/semi-cold secondary
- The whole RQ5 semi-cold multiseed result (3B vs ASL), arms A–H, stage 3 — keep as **secondary
  operational** benchmark; the strict-cold repeated result becomes the primary cold contribution.

## Acceptance
no old result deleted · no old result silently corrected · every old result has a relabeling
instruction · strict-cold artifacts (`strict_cold_split/`) remain a separate, clearly-named tree.
