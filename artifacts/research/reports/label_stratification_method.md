# Label Stratification Method

How every adverse-event / disease label is assigned to one of four prediction layers. Implemented in
`src/ddi_risk_explorer/research/label_layers.py`; reproducible and saved.

## Inputs

- `rq5_full_label_band_index.csv` — one row per label: `meddra_id`, `name`, `col` (global column
  index), `train_freq` (positive count in the **cold-train** split), `severity`
  (mild / moderate / serious / severe / fatal).
- `LayerConfig` (defaults mirror the project's `band_of`):
  - `mode`: `frequency` (fixed thresholds) or `quantile` (data-driven cutoffs).
  - `common_min=200`, `mid_min=50`, `rare_min=10`.
  - `serious_severities = {serious, severe, fatal}`.
  - `serious_labels`: optional list of `meddra_id`s **or** names forced serious (the configurable
    taxonomy placeholder — use it when a curated serious-event list becomes available).
  - `serious_overrides_rare_only=True`: seriousness only re-routes the rare end, never demotes a
    frequent label.

## Algorithm

For each label:

1. **Frequency band** from `train_freq`: `common (≥200) · mid (50–199) · rare (10–49) ·
   extreme (1–9) · absent (0)`. (Quantile mode replaces the cutoffs with quantiles of the positive
   frequencies.)
2. **Seriousness flag** `is_serious` = severity ∈ serious set **OR** `meddra_id`/`name` ∈
   `serious_labels`.
3. **Layer**:
   - `serious_rare` if `is_serious` **and** band ∈ {rare, extreme, absent};
   - else `common` if band = common;
   - else `mid` if band = mid;
   - else `rare` (the non-serious rare / extreme / absent labels).

Absent (frequency-0) labels are kept (no-drop) and routed by seriousness; they have no training
positives, so they appear in their layer's head but receive no positive gradient and are counted as
non-evaluable in that split.

## Default result (committed)

From `label_layer_counts.md`:

| Layer | #labels | #train positives | % of positives | #serious | trainable | freq range |
|---|---:|---:|---:|---:|---:|---|
| common | 4,684 | 24,489,959 | **98.873%** | 920 | 4,684 | 200–93,230 |
| mid | 1,967 | 210,052 | 0.848% | 376 | 1,967 | 50–199 |
| rare | 4,879 | 56,075 | 0.226% | 0 | 4,519 | 0–49 |
| serious_rare | 1,195 | 13,116 | **0.053%** | 1,195 | 1,098 | 0–49 |

The headline fact the framework exists to address: **the common layer holds 98.9% of all positive
examples; serious_rare holds 0.053%.** A single head trained on that distribution optimises the
common labels by construction.

## Outputs (saved to `artifacts/research/rq5/`)

- **`label_layers.csv`** — per label: `meddra_id, name, col, train_freq, freq_band, severity,
  is_serious, layer, n_positives, pct_of_total_positives`.
- **`label_layer_summary.json`** — per layer: `n_labels, n_train_positives, pct_of_total_positives,
  n_serious, n_evaluable_trainable, freq_min, freq_max`.
- **`label_layer_counts.md`** — the human-readable table above.

## Reproduce

```
python -m src.ddi_risk_explorer.research.label_layers
```

## Notes / assumptions

- `train_freq` is the **cold-train** positive count, so the band/layer mapping is fixed independent
  of the warm/cold evaluation split (a label keeps its layer in both experiments — required for a
  fair per-layer comparison across splits).
- Severity comes from the project's auditable keyword map (`research/severity.py`); replacing it with
  a curated clinical serious-event list is a one-line config change (`serious_labels`), and the
  mapping is re-saved deterministically.
