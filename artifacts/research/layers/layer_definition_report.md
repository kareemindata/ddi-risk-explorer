# Canonical Layer Definition — Phase 2

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 9133051 · script scripts/phase2_layer_schema.py · computed from committed data.

## One schema, three orthogonal axes + one derived view

**Axis 1 — frequency band** (by FULL-universe `train_freq`; exactly one per label;
`absent_untrainable` kept SEPARATE from `extreme`):

| band | rule | #labels |
|---|---|---:|
| common | train_freq >= 200 | 4,684 |
| mid | 50-199 | 1,967 |
| rare | 10-49 | 2,363 |
| extreme | 1-9 | 3,254 |
| absent_untrainable | 0 | 457 |

(Recomputed band == committed `band_index.band`: **True**.)

**Axis 2 — severity heuristic** (from `research/severity.py`, a keyword map, NOT clinical truth):

| severity_axis | #labels |
|---|---:|
| non_serious_or_unknown | 10,234 |
| serious_heuristic | 1,070 |
| severe_heuristic | 1,382 |
| fatal_heuristic | 39 |
| ambiguous | 0 (reserved schema slot) |

> **Medical-validity caveat (loud).** **9,448 / 12,725 labels
> (74%)** receive their severity by DEFAULT FALLBACK
> ("moderate", no keyword matched) — flagged in `severity_is_default_fallback`. The heuristic
> silently assigns `severity_weight=2.0` to this majority. Severity is a prioritization heuristic,
> not a clinical seriousness label. Replace with an IME / expert map before any clinical reading.

**Axis 3 — evidence status** (label-level; only disproportionality computable now):

- `disproportionality_supported` = `has_disproportionality_signal_pair` (is_signal = a label has
  >=1 pair crossing PRR/ROR/IC; a weak OR-over-pairs existence test, NOT label-level validation).
- `unsupported_or_unknown` otherwise. `external_public_evidence_supported`, `expert_adjudicated`,
  `confounded_or_ambiguous`, `label_name_only` = schema slots, **unavailable** (no fabrication).

## Derived view — serious_rare (NOT a competing band)

`serious_rare = frequency_band in {rare, extreme} AND severity_axis in
{serious_heuristic, severe_heuristic, fatal_heuristic}` — **absent EXCLUDED**.

| quantity | value |
|---|---:|
| serious_rare_total (canonical) | **1,098** |
| serious_rare_test_evaluable (canonical) | **771** |
| serious_rare_total (OLD 4-stratum, included absent) | 1,195 |
| difference (= absent-serious labels excluded by canonical) | 97 |

## Acceptance criteria
- [x] every label has exactly one frequency band (recompute == committed: True)
- [x] serious_rare is a derived boolean/view, not a competing band
- [x] absent_untrainable separate from extreme (457 vs 3,254)
- [x] `layer_index.csv` regenerable; figures/tables can be rebuilt from it later
