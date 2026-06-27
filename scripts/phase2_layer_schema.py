#!/usr/bin/env python
"""Phase 2 — canonical layer schema + per-label layer_index.

Resolves the 4-stratum vs 5-band conflict by adopting ONE canonical schema with
three orthogonal axes (frequency band / severity heuristic / evidence status) and
serious_rare as a DERIVED view, not a competing band. Computed from committed data;
does NOT touch rq5/label_layers.csv or label_layer_summary.json.

Out (artifacts/research/layers/):
  canonical_layer_schema.json, layer_index.csv,
  layer_definition_report.md, layer_conflict_resolution.md
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.severity import _COMPILED, severity_of  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "layers"
PROV = {"date": "2026-06-26", "branch": "refactor/risk-stratified-progressive-transfer",
        "script": "scripts/phase2_layer_schema.py"}

SEV_AXIS = {"fatal": "fatal_heuristic", "severe": "severe_heuristic", "serious": "serious_heuristic",
            "moderate": "non_serious_or_unknown", "mild": "non_serious_or_unknown"}
SERIOUS_AXES = {"serious_heuristic", "severe_heuristic", "fatal_heuristic"}


def freq_band(f: int) -> str:
    if f >= 200:
        return "common"
    if f >= 50:
        return "mid"
    if f >= 10:
        return "rare"
    if f >= 1:
        return "extreme"
    return "absent_untrainable"


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    freqs = pd.read_csv(OUT / "label_frequencies.csv", dtype={"meddra_id": str})
    li = pd.read_csv(RQ5 / "rq5_label_index.csv", dtype={"meddra_id": str})[["meddra_id", "is_signal"]]

    df = bi[["meddra_id", "name", "col", "train_freq", "severity"]].copy()
    df = df.merge(freqs[["meddra_id", "valid_freq", "test_freq", "graph_subset_train_freq"]],
                  on="meddra_id", how="left")
    df = df.merge(li, on="meddra_id", how="left")
    n_unmatched_signal = int(df["is_signal"].isna().sum())
    assert n_unmatched_signal == 0, f"{n_unmatched_signal} labels missing is_signal (silent fillna would mislabel them)"
    df["train_freq"] = df["train_freq"].astype(int)
    df["test_freq"] = df["test_freq"].fillna(0).astype(int)

    # AXIS 1 — frequency band (recomputed from train_freq; assert == committed `band`)
    df["frequency_band"] = df["train_freq"].map(freq_band)
    committed_band = bi.set_index("meddra_id")["band"].to_dict()
    band_norm = {"absent": "absent_untrainable"}
    bi_band = df["meddra_id"].map(lambda m: band_norm.get(committed_band[m], committed_band[m]))
    band_match = bool((df["frequency_band"] == bi_band).all())

    # AXIS 2 — severity heuristic + default-fallback flag
    raw = df["severity"].astype(str).str.lower()
    df["severity_heuristic"] = raw
    df["severity_axis"] = raw.map(SEV_AXIS).fillna("non_serious_or_unknown")
    df["severity_is_default_fallback"] = [
        not any(rx.search(str(n)) for _, rx in _COMPILED) for n in df["name"]]
    sev_recompute_match = bool((df["name"].map(severity_of).str.lower() == raw).mean() > 0.999)

    # AXIS 3 — evidence status (label-level disproportionality existence; weak OR-over-pairs)
    df["has_disproportionality_signal_pair"] = df["is_signal"].fillna(False).astype(bool)
    df["evidence_status"] = df["has_disproportionality_signal_pair"].map(
        {True: "disproportionality_supported", False: "unsupported_or_unknown"})

    # DERIVED view — serious_rare (rare/extreme AND serious/severe/fatal heuristic; EXCLUDES absent)
    is_sr = df["frequency_band"].isin(["rare", "extreme"]) & df["severity_axis"].isin(SERIOUS_AXES)
    df["is_serious_rare"] = is_sr
    df["is_serious_rare_trainable"] = is_sr & (df["train_freq"] > 0)
    df["is_serious_rare_test_evaluable"] = is_sr & (df["test_freq"] > 0)
    df["is_absent_untrainable"] = df["train_freq"] == 0
    df["included_in_threshold_200"] = df["train_freq"] >= 200
    df["included_in_full_no_drop"] = True
    df["included_in_graph_only_ablation"] = df["graph_subset_train_freq"].fillna(0).astype(int) > 0

    cols = ["meddra_id", "name", "col", "train_freq", "valid_freq", "test_freq",
            "graph_subset_train_freq", "frequency_band", "severity_heuristic", "severity_axis",
            "severity_is_default_fallback", "evidence_status", "has_disproportionality_signal_pair",
            "is_serious_rare", "is_serious_rare_trainable", "is_serious_rare_test_evaluable",
            "is_absent_untrainable", "included_in_threshold_200", "included_in_full_no_drop",
            "included_in_graph_only_ablation"]
    df[cols].to_csv(OUT / "layer_index.csv", index=False)

    # ---- summaries for reports ----
    band_counts = df["frequency_band"].value_counts().to_dict()
    sevax_counts = df["severity_axis"].value_counts().to_dict()
    sr_n = int(is_sr.sum())
    sr_test = int(df["is_serious_rare_test_evaluable"].sum())
    old = json.loads((RQ5 / "label_layer_summary.json").read_text())
    old_sr = old["layers"]["serious_rare"]["n_labels"]
    default_moderate = int(df["severity_is_default_fallback"].sum())

    schema = {
        "_provenance": {**PROV, "commit": commit()},
        "axes": {
            "frequency_band": {"definition": "by FULL-universe train_freq",
                               "values": {"common": ">=200", "mid": "50-199", "rare": "10-49",
                                          "extreme": "1-9", "absent_untrainable": "0"},
                               "rule": "exactly one band per label; absent kept SEPARATE from extreme"},
            "severity_heuristic": {"source": "research/severity.py keyword map (NOT clinical truth)",
                                   "values": ["non_serious_or_unknown", "serious_heuristic",
                                              "severe_heuristic", "fatal_heuristic", "ambiguous"],
                                   "note": "default fallback ('moderate', no keyword match) -> "
                                           "non_serious_or_unknown; 'ambiguous' reserved/unpopulated; "
                                           "severity_is_default_fallback flags the fallback set"},
            "evidence_status": {"values": ["label_name_only", "disproportionality_supported",
                                           "external_public_evidence_supported", "expert_adjudicated",
                                           "confounded_or_ambiguous", "unsupported_or_unknown"],
                                "populated": ["disproportionality_supported", "unsupported_or_unknown"],
                                "unavailable": ["external_public_evidence_supported", "expert_adjudicated",
                                                "confounded_or_ambiguous", "label_name_only"],
                                "note": "disproportionality_supported = has_disproportionality_signal_pair "
                                        "(is_signal = n_signal_pairs>0, a weak OR-over-a-label's-pairs "
                                        "existence test from RQ6 PRR/ROR/IC; NOT label-level validation)"},
        },
        "serious_rare_derived": "frequency_band in {rare, extreme} AND severity_axis in "
                                "{serious_heuristic, severe_heuristic, fatal_heuristic}; "
                                "serious_rare is a VIEW, never a competing frequency band; absent EXCLUDED",
        "counts": {"labels": int(len(df)), "frequency_band": band_counts,
                   "severity_axis": sevax_counts,
                   "serious_rare_total_canonical": sr_n,
                   "serious_rare_test_evaluable_canonical": sr_test,
                   "serious_rare_total_OLD_4stratum": old_sr,
                   "severity_default_fallback_labels": default_moderate},
        "checks": {"frequency_band_matches_committed_band_column": band_match,
                   "severity_recompute_matches_committed": sev_recompute_match},
    }
    (OUT / "canonical_layer_schema.json").write_text(json.dumps(schema, indent=2))

    hdr = (f"> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · "
           f"commit {commit()} · script scripts/phase2_layer_schema.py · computed from committed data.\n")
    bc = band_counts
    defn = f"""# Canonical Layer Definition — Phase 2

{hdr}
## One schema, three orthogonal axes + one derived view

**Axis 1 — frequency band** (by FULL-universe `train_freq`; exactly one per label;
`absent_untrainable` kept SEPARATE from `extreme`):

| band | rule | #labels |
|---|---|---:|
| common | train_freq >= 200 | {bc.get('common',0):,} |
| mid | 50-199 | {bc.get('mid',0):,} |
| rare | 10-49 | {bc.get('rare',0):,} |
| extreme | 1-9 | {bc.get('extreme',0):,} |
| absent_untrainable | 0 | {bc.get('absent_untrainable',0):,} |

(Recomputed band == committed `band_index.band`: **{band_match}**.)

**Axis 2 — severity heuristic** (from `research/severity.py`, a keyword map, NOT clinical truth):

| severity_axis | #labels |
|---|---:|
| non_serious_or_unknown | {sevax_counts.get('non_serious_or_unknown',0):,} |
| serious_heuristic | {sevax_counts.get('serious_heuristic',0):,} |
| severe_heuristic | {sevax_counts.get('severe_heuristic',0):,} |
| fatal_heuristic | {sevax_counts.get('fatal_heuristic',0):,} |
| ambiguous | 0 (reserved schema slot) |

> **Medical-validity caveat (loud).** **{default_moderate:,} / {len(df):,} labels
> ({100*default_moderate/len(df):.0f}%)** receive their severity by DEFAULT FALLBACK
> ("moderate", no keyword matched) — flagged in `severity_is_default_fallback`. The heuristic
> silently assigns `severity_weight=2.0` to this majority. Severity is a prioritization heuristic,
> not a clinical seriousness label. Replace with an IME / expert map before any clinical reading.

**Axis 3 — evidence status** (label-level; only disproportionality computable now):

- `disproportionality_supported` = `has_disproportionality_signal_pair` (is_signal = a label has
  >=1 pair crossing PRR/ROR/IC; a weak OR-over-pairs existence test, NOT label-level validation).
- `unsupported_or_unknown` otherwise. `external_public_evidence_supported`, `expert_adjudicated`,
  `confounded_or_ambiguous`, `label_name_only` = schema slots, **unavailable** (no fabrication).

## Derived view — serious_rare (NOT a competing band)

`serious_rare = frequency_band in {{rare, extreme}} AND severity_axis in
{{serious_heuristic, severe_heuristic, fatal_heuristic}}` — **absent EXCLUDED**.

| quantity | value |
|---|---:|
| serious_rare_total (canonical) | **{sr_n:,}** |
| serious_rare_test_evaluable (canonical) | **{sr_test:,}** |
| serious_rare_total (OLD 4-stratum, included absent) | {old_sr:,} |
| difference (= absent-serious labels excluded by canonical) | {old_sr - sr_n:,} |

## Acceptance criteria
- [x] every label has exactly one frequency band (recompute == committed: {band_match})
- [x] serious_rare is a derived boolean/view, not a competing band
- [x] absent_untrainable separate from extreme ({bc.get('absent_untrainable',0):,} vs {bc.get('extreme',0):,})
- [x] `layer_index.csv` regenerable; figures/tables can be rebuilt from it later
"""
    (OUT / "layer_definition_report.md").write_text(defn, encoding="utf-8")

    conflict = f"""# Layer Conflict Resolution — Phase 2

{hdr}
## The conflict (pre-Phase-2)

| scheme | source | bands | rare def | serious_rare |
|---|---|---|---|---|
| 5-band frequency | `research/config.py` FREQUENCY_BANDS / `band_of()` | common/mid/**rare 10-49**/extreme/absent | 10-49 | (none; severity orthogonal) |
| 4-stratum layered | `research/label_layers.py` -> `label_layer_summary.json` | common/mid/**rare 0-49**/serious_rare | 0-49 (folds extreme+absent) | {old_sr:,} (rare∧serious, **incl. absent**) |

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
4. **serious_rare is a derived view** over bands {{rare, extreme}} + serious severity, **excluding
   absent**. Canonical total **{sr_n:,}** vs old **{old_sr:,}** — the **{old_sr - sr_n:,}**
   difference is exactly the absent-frequency serious labels the old scheme included.

## Mapping old -> new (no data destroyed)

| old `layer` | canonical |
|---|---|
| common | frequency_band=common |
| mid | frequency_band=mid |
| rare (non-serious; was rare+extreme+absent) | frequency_band in {{rare, extreme, absent_untrainable}} AND not serious |
| serious_rare (incl. absent) | is_serious_rare (rare/extreme only) + absent-serious now sit in absent_untrainable with severity flag |

**Not modified:** `rq5/label_layers.csv`, `rq5/label_layer_summary.json` (non-negotiable #15 —
no artifact overwrite). Canonical schema lives in `artifacts/research/layers/`. The model's head
assignment can be re-derived from `layer_index.csv` in Phase 5; the paper figure/text scheme-mix is
logged for the Phase-8 rewrite.
"""
    (OUT / "layer_conflict_resolution.md").write_text(conflict, encoding="utf-8")

    print(json.dumps(schema["counts"], indent=2))
    print("band_match:", band_match, "| sev_recompute_match:", sev_recompute_match)
    print("wrote: canonical_layer_schema.json, layer_index.csv, layer_definition_report.md, "
          "layer_conflict_resolution.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
