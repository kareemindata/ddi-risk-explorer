# Layer Conflict Resolution — Phase 2

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 9133051 · script scripts/phase2_layer_schema.py · computed from committed data.

## The conflict (pre-Phase-2)

| scheme | source | bands | rare def | serious_rare |
|---|---|---|---|---|
| 5-band frequency | `research/config.py` FREQUENCY_BANDS / `band_of()` | common/mid/**rare 10-49**/extreme/absent | 10-49 | (none; severity orthogonal) |
| 4-stratum layered | `research/label_layers.py` -> `label_layer_summary.json` | common/mid/**rare 0-49**/serious_rare | 0-49 (folds extreme+absent) | 1,195 (rare∧serious, **incl. absent**) |

The `layer` column in `label_layers.csv` is a **derived modeling head-assignment**: it folds
extreme + absent into "rare" and promotes serious rare/extreme/**absent** labels into a
`serious_rare` head that competes with the frequency bands. That is why the shipped
`paper_ieee` mixed numbers (Fig. 2 used 4-stratum counts; §III used 5-band + "771"; Fig. 7 plotted
5 bands).

## Resolution (canonical, adopted)

1. **Frequency band is the 5-band scheme** (common/mid/rare 10-49/extreme/**absent_untrainable**).
   `absent_untrainable` is NOT folded into extreme; `rare` is NOT 0-49.
2. **Severity is a separate axis** (heuristic; default-fallback flagged).
3. **Evidence is a separate axis** (disproportionality now; external/expert later).
4. **serious_rare is a derived view** over bands {rare, extreme} + serious severity, **excluding
   absent**. Canonical total **1,098** vs old **1,195** — the **97**
   difference is exactly the absent-frequency serious labels the old scheme included.

## Mapping old -> new (no data destroyed)

| old `layer` | canonical |
|---|---|
| common | frequency_band=common |
| mid | frequency_band=mid |
| rare (non-serious; was rare+extreme+absent) | frequency_band in {rare, extreme, absent_untrainable} AND not serious |
| serious_rare (incl. absent) | is_serious_rare (rare/extreme only) + absent-serious now sit in absent_untrainable with severity flag |

**Not modified:** `rq5/label_layers.csv`, `rq5/label_layer_summary.json` (non-negotiable #15 —
no artifact overwrite). Canonical schema lives in `artifacts/research/layers/`. The model's head
assignment can be re-derived from `layer_index.csv` in Phase 5; the paper figure/text scheme-mix is
logged for the Phase-8 rewrite.
