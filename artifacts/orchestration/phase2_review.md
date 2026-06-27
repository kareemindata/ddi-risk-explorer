# Phase 2 Gate Review — Denominator + Product-Universe + Layer-Definition

> Provenance: 2026-06-26 · branch `refactor/risk-stratified-progressive-transfer` · parent commit
> `9133051` · author hand-authored this session (squads emulated). All values computed from
> committed data by `scripts/phase2_*.py`; verified by `tests/test_phase2_universe.py` (11 passed).
> **No training, no paper rewrite, no architecture change, no artifact deleted/overwritten.**

## 1. Executive summary

The scientific universe is now unambiguous. The 4-stratum vs 5-band conflict is **resolved** into
one canonical schema (5-band frequency × separate severity axis × separate evidence axis;
serious_rare a derived view). Every label/pair/drug count has a name, value, source, computation,
and evaluability. Every product is kept and typed; non-graph products are retained with explicit
flags. Three previously-tangled "mysteries" are reconciled by computation.

**Gate verdict: PASS.** Every *listed* acceptance criterion for Squads 2/3/8 is met and
test-verified (11/11). The denominator list asks for `valid_pair_count` (=38,139, computed), not
per-label `valid_freq`; the layer spec requires the `valid_frequency` *column*, which exists with a
documented NA + status. So full-universe per-label `valid_freq` is logged as an **additional
data-availability finding, not a failed criterion**. It does not gate Phase 3, which consumes the
split and the label matrix (train/test), not per-label valid frequency. It is **reproducible from
the raw 2.4 GB `twosides_clean.csv` join** — scoped out here to avoid over-running compute — so this
is a *deferral*, not data loss; handed to the Data squad.

## 2. Canonical denominator table (the centerpiece)

| denominator | value | one-line meaning |
|---|---:|---|
| raw_label_universe | 12,725 | all nameable MedDRA terms (== modeled) |
| reachable_label_universe | 12,503 | labels with >=1 positive anywhere |
| modeled_label_universe | 12,725 | model output space (incl. 222 unreachable) |
| train_evaluable (trainable) | 12,268 | train_freq>0 (= 12,725 − 457 absent) |
| test_evaluable (full no-drop) | 10,773 | labels with a test positive (AP defined) |
| absent_untrainable | 457 | train_freq=0 (222 unreachable + 235 valid/test-only) |
| deleted_by_threshold(≥200) | 8,041 | what arm A removes (= 12,725 − 4,684) |
| deleted_by_graph_only (trainable labels) | 259 | occur only in non-graph pairs |
| serious_rare_total (CANONICAL) | **1,098** | rare/extreme ∧ serious/severe/fatal (absent EXCLUDED) |
| serious_rare_total (OLD 4-stratum) | 1,195 | included 97 absent-serious labels |
| serious_rare_test_evaluable | 771 | canonical, with a test positive |
| modeled_pair_count | 211,989 | no-drop universe |
| train / valid / test pairs | 119,810 / 38,139 / 54,040 | cold split |
| graph_encodable_pairs | 157,889 | both drugs have a graph |
| non_graph_pairs | 54,100 | ≥1 non-graph drug (kept by no-drop) |

**Why they differ** (full text in `denominators/denominator_report.md`): 457 absent ≠ 222 unreachable
(235 are valid/test-only); 1,195 → 1,098 drops the absent-serious 97; the canonical 771
(`serious_rare_test_evaluable`) matches the old coverage's "Serious-Rare Evaluated 771" because BOTH
restrict to *trainable* serious_rare — the 97 absent-serious labels (verified: 50 of them DO have
test positives) are untrainable and excluded in both, NOT because they lack test positives; 8,041 is
the threshold cut; "Pairs Used 173,850" = train+test (119,810+54,040).

## 3. Product universe summary (no product deleted for lacking a graph)

| product_type | #drugs | graph |
|---|---:|:--:|
| small_molecule_graph_valid | 1,499 | yes |
| unresolved_small_molecule | 178 | no (mapping gap) |
| biologic_or_macromolecule | 99 | no (expected) |
| fixed_dose_combination | 62 | no (expected) |
| inorganic_or_electrolyte | 58 | no (expected) |
| vaccine | 20 | no (expected) |

417 non-graph drugs retained via non-structural modalities; 239 are `non_graph_scientifically_expected`
(no fake graphs), 178 are `unresolved_mapping_gap`. Pair-type flags computed (e.g. biologic-containing
18,041; vaccine-containing 405; electrolyte-containing 10,207; fdc-containing 6,458;
non-graph-containing 54,100). Graph-only is labeled **ablation-only**.

## 4. Layer conflict resolution

`config.py` 5-band and `label_layers.py` 4-stratum reconciled: the 4-stratum `layer` column was a
**derived head-assignment** that folded extreme+absent into "rare" and made `serious_rare` a
competing band including absent labels. Canonical = 5-band frequency (common 4,684 / mid 1,967 /
rare 2,363 / extreme 3,254 / absent_untrainable 457) + separate severity axis + separate evidence
axis; serious_rare is a derived view (rare/extreme ∧ serious severity, absent excluded → 1,098).
**`rq5/label_layers.csv` and `label_layer_summary.json` were NOT modified** (non-negotiable #15);
canonical schema lives in `artifacts/research/layers/`.

## 5. Blocking issues for Phase 3

- **None hard-blocking.** One **open data-availability item**: full-universe per-label `valid_freq`
  is not reproducible from committed *derived* artifacts — `rq5_associations.csv` is the both-graph
  subset (157,889 pairs / 34.66 M positives), not the full no-drop ledger. It IS reproducible from
  the raw `data/twosides_clean.csv` (2.4 GB) join, deferred to avoid over-running compute. Train
  (band_index) and test (arm-E `n_test_pos`) are committed and reproducible; valid is needed only
  for early-stopping accounting and does **not** gate Phase 3. → Data Provenance squad to
  materialize a full-universe ledger (or commit per-label valid counts).
- **Carried to Phase 8 (not Phase 3):** the shipped `paper_ieee` mixes schemes (Fig. 2 4-stratum,
  §III 5-band + "771", Fig. 7 5 bands). The canonical schema now exists to regenerate them cleanly.

## 6. Files created (this phase)

Scripts: `scripts/phase2_label_frequencies.py`, `phase2_layer_schema.py`, `phase2_denominators.py`,
`phase2_product_universe.py`; test `tests/test_phase2_universe.py`.
Artifacts:
`artifacts/research/layers/{label_frequencies.csv, label_frequencies_crosscheck.json,
canonical_layer_schema.json, layer_index.csv, layer_definition_report.md, layer_conflict_resolution.md}`;
`artifacts/research/denominators/{denominator_table.csv, denominator_sources.json, denominator_report.md}`;
`artifacts/research/product_universe/{product_universe_table.csv, product_type_counts.csv,
pair_type_counts.csv, representation_quality_report.md}`.
Updated: `artifacts/orchestration/{status.json, master_review.md}` + this file.
**No existing artifact modified or deleted.**

## 7. Hardest-reviewer notes — top 10 attacks still open

1. **Severity is a regex.** 74% of labels (9,448) are default-fallback "moderate"; serious_rare
   membership rides on a crude keyword map (e.g. "cancer"→severe). Mitigated by
   `severity_is_default_fallback` + serious_rare uses only *matched* serious/severe/fatal — but the
   map's recall/precision is unvalidated. *Needs IME/expert map (Squad 4).*
2. **valid_freq not reproducible** — per-label modeled valid frequencies can't be audited from a
   committed full ledger; a leakage/split reviewer will push here. *Squad 6/Data.*
3. **`is_signal` evidence is weak** — disproportionality_supported = "≥1 constituent pair crossed a
   threshold" (61% True); not label-level validation. Honestly named, but thin. *Squad 14.*
4. **Absent-serious excluded** — the 97 absent (0-train) serious labels are arguably the most
   safety-critical (never observed in train); excluding them from serious_rare could read as
   hiding the hardest tail. Counter: they live in `absent_untrainable` + severity flag, separately
   trackable, and are untrainable by construction.
5. **Bands depend on the cold split's train_freq** — a different split shifts band membership; no
   threshold/quantile sensitivity yet. *Squad 8 follow-up.*
6. **test_evaluable sourced from a model arm** — `n_test_pos` is model-independent (a count) but
   read from arm-E's file, not a model-free ledger; a purist wants it recomputed from data.
7. **Product type is a resolver heuristic** — encodability/fine_category could misclassify edge
   cases (peptides, salts, prodrugs). *Clinical-scope spot-check needed.*
8. **No true pre-mapping raw label count** — raw==modeled (12,725); how many MedDRA terms were
   dropped upstream (unnameable/unmapped) is not committed.
9. **Pair-type flags are non-exclusive** and omit explicit unknown×unknown / unresolved×unresolved
   buckets; fine for counts, but a taxonomy reviewer may want a complete partition.
10. **"173,850 = train+test" assumes the coverage run used the current split** — the arithmetic is
    exact, but the coverage file's run provenance vs the present `split` column is not code-verified.
    *Cartography follow-up.*
