"""Label stratification into clinically + statistically meaningful LAYERS.

The single giant imbalanced label space is decomposed into four layers:

  Layer 1  common        most frequent adverse events (strong shared signal)
  Layer 2  mid           mid-frequency (benefits from common-layer transfer)
  Layer 3  rare          low-frequency, NOT flagged serious
  Layer 4  serious_rare  rarity COMBINED WITH clinical seriousness

Layer 4 is NOT defined by frequency alone: a label is serious_rare if it is rare
(or extreme / absent) AND it is clinically serious — either by severity metadata
(severity in {serious, severe, fatal}) or by an explicit configurable serious-label
list / taxonomy. A *frequent* serious label stays in `common` (it has ample signal);
the override only pulls serious labels out of the rare end of the distribution.

Assignment is reproducible and saved to:
  label_layers.csv           per-label: id, name, col, freq, band, severity, is_serious, layer, n_pos, pct_pos
  label_layer_summary.json   per-layer: n_labels, n_positives, pct_positives, n_serious, freq range
  label_layer_counts.md      a human-readable table
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SERIOUS_SEVERITIES = ("serious", "severe", "fatal")
LAYER_ORDER = ("common", "mid", "rare", "serious_rare")


@dataclass
class LayerConfig:
    """How to stratify. Frequency thresholds match the project's band_of()."""
    mode: str = "frequency"                 # "frequency" | "quantile"
    common_min: int = 200                   # >= -> common
    mid_min: int = 50                        # [50,200) -> mid
    rare_min: int = 10                       # [10,50)  -> rare ; [1,10) extreme ; 0 absent
    quantiles: tuple = (0.50, 0.80, 0.95)   # used only when mode == "quantile"
    serious_severities: tuple = SERIOUS_SEVERITIES
    serious_labels: list = field(default_factory=list)  # extra meddra_ids OR names forced serious
    serious_overrides_rare_only: bool = True            # serious only re-routes rare/extreme/absent


def _freq_band(freq: int, c: LayerConfig) -> str:
    if freq >= c.common_min:
        return "common"
    if freq >= c.mid_min:
        return "mid"
    if freq >= c.rare_min:
        return "rare"
    if freq >= 1:
        return "extreme"
    return "absent"


def _quantile_band(freq: int, cuts: dict) -> str:
    if freq <= 0:
        return "absent"
    if freq >= cuts["common"]:
        return "common"
    if freq >= cuts["mid"]:
        return "mid"
    if freq >= cuts["rare"]:
        return "rare"
    return "extreme"


def assign_layers(band_index: pd.DataFrame, cfg: LayerConfig | None = None) -> pd.DataFrame:
    """Assign every label to a layer. `band_index` needs columns:
    meddra_id, name, col, train_freq, severity. Returns the enriched frame."""
    cfg = cfg or LayerConfig()
    df = band_index.copy()
    df["train_freq"] = df["train_freq"].astype(int)

    if cfg.mode == "quantile":
        pos = df.loc[df.train_freq > 0, "train_freq"]
        cuts = {"common": float(pos.quantile(cfg.quantiles[2])),
                "mid": float(pos.quantile(cfg.quantiles[1])),
                "rare": float(pos.quantile(cfg.quantiles[0]))}
        df["freq_band"] = [_quantile_band(int(f), cuts) for f in df.train_freq]
    else:
        df["freq_band"] = [_freq_band(int(f), cfg) for f in df.train_freq]

    sev = df.get("severity", pd.Series(["" for _ in range(len(df))])).astype(str).str.lower()
    forced = set(str(x) for x in cfg.serious_labels)
    is_serious = (
        sev.isin([s.lower() for s in cfg.serious_severities])
        | df["meddra_id"].astype(str).isin(forced)
        | df["name"].astype(str).isin(forced)
    )
    df["is_serious"] = is_serious.to_numpy()

    rare_end = {"rare", "extreme", "absent"}
    layers = []
    for band, ser in zip(df["freq_band"], df["is_serious"]):
        serious_route = ser and (band in rare_end or not cfg.serious_overrides_rare_only)
        if serious_route and band != "common" and band != "mid":
            layers.append("serious_rare")
        elif band == "common":
            layers.append("common")
        elif band == "mid":
            layers.append("mid")
        else:  # rare / extreme / absent, not serious
            layers.append("rare")
    df["layer"] = layers
    return df


def summarize(df: pd.DataFrame) -> dict:
    total_pos = int(df["train_freq"].sum())
    out = {"total_labels": int(len(df)), "total_train_positives": total_pos, "layers": {}}
    for layer in LAYER_ORDER:
        sub = df[df.layer == layer]
        npos = int(sub["train_freq"].sum())
        out["layers"][layer] = {
            "n_labels": int(len(sub)),
            "n_train_positives": npos,
            "pct_of_total_positives": round(100.0 * npos / max(total_pos, 1), 4),
            "n_serious": int(sub["is_serious"].sum()),
            "n_evaluable_trainable": int((sub["train_freq"] > 0).sum()),
            "freq_min": int(sub["train_freq"].min()) if len(sub) else 0,
            "freq_max": int(sub["train_freq"].max()) if len(sub) else 0,
        }
    return out


def counts_markdown(summary: dict) -> str:
    lines = ["# Label-layer counts\n",
             f"Total labels **{summary['total_labels']:,}** · total train positives "
             f"**{summary['total_train_positives']:,}**\n",
             "| Layer | #labels | #train positives | % of positives | #serious | trainable | freq range |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for layer in LAYER_ORDER:
        s = summary["layers"][layer]
        lines.append(f"| {layer} | {s['n_labels']:,} | {s['n_train_positives']:,} | "
                     f"{s['pct_of_total_positives']:.3f}% | {s['n_serious']:,} | "
                     f"{s['n_evaluable_trainable']:,} | {s['freq_min']}–{s['freq_max']} |")
    lines.append("\n*Layer 4 (serious_rare) = rarity ∧ clinical seriousness "
                 "(severity ∈ {serious,severe,fatal} or configured serious-label list).*")
    return "\n".join(lines)


def build_and_save(band_index_csv: Path, out_dir: Path, cfg: LayerConfig | None = None) -> pd.DataFrame:
    bi = pd.read_csv(band_index_csv, dtype={"meddra_id": str})
    if "train_freq" not in bi.columns:
        raise ValueError("band_index needs a train_freq column")
    df = assign_layers(bi, cfg)
    total = int(df["train_freq"].sum())
    df["n_positives"] = df["train_freq"].astype(int)
    df["pct_of_total_positives"] = (100.0 * df["train_freq"] / max(total, 1)).round(5)
    keep = ["meddra_id", "name", "col", "train_freq", "freq_band", "severity",
            "is_serious", "layer", "n_positives", "pct_of_total_positives"]
    out_dir.mkdir(parents=True, exist_ok=True)
    df[keep].sort_values(["layer", "train_freq"], ascending=[True, False]).to_csv(
        out_dir / "label_layers.csv", index=False)
    summary = summarize(df)
    (out_dir / "label_layer_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "label_layer_counts.md").write_text(counts_markdown(summary), encoding="utf-8")
    return df


def load_layer_cols(label_layers_csv: Path) -> dict:
    """layer -> sorted list of global column indices (for the model's heads)."""
    df = pd.read_csv(label_layers_csv)
    return {layer: sorted(df.loc[df.layer == layer, "col"].astype(int).tolist())
            for layer in LAYER_ORDER}


if __name__ == "__main__":
    import sys
    ROOT = Path(__file__).resolve().parents[3]
    RQ5 = ROOT / "artifacts" / "research" / "rq5"
    df = build_and_save(RQ5 / "rq5_full_label_band_index.csv", RQ5, LayerConfig())
    print(df["layer"].value_counts().to_string())
    print("\nsaved: label_layers.csv, label_layer_summary.json, label_layer_counts.md ->", RQ5)
    sys.exit(0)
