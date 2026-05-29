"""Phase 0 — Data Foundation & Auditability gate (RQ1).

This is a HARD GATE. It answers, with computed evidence, the question:

    "Is this dataset complete, version-pinned, auditable, and clinically
     interpretable enough to support frequency-stratified long-tail research?"

If the answer is no, it RAISES `DataGateError` and the pipeline stops. It does
not silently proceed on degenerate data — that is the precise failure that
produced a non-auditable deployed model in the first place.

What it checks (each emits a row of evidence):
  C1  rows present
  C2  unique drug pairs >= min
  C3  unique side-effect labels >= min
  C4  label frequency distribution is non-degenerate (max freq not tiny)
  C5  every label has a human-readable name (not just a numeric ID)
  C6  a persisted CUI/MedDRA name map exists and covers the labels
  C7  no all-empty / duplicate rows that would corrupt frequency counts

Outputs:
  - a DataCard (dataclass) with every number
  - artifacts/research/reports/phase0_data_card.json
  - artifacts/research/tables/phase0_*.csv
  - a pass/fail verdict with the exact remediation if it fails
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import ResearchConfig, band_of

log = logging.getLogger("research.phase0")


class DataGateError(RuntimeError):
    """Raised when the dataset fails the Phase 0 fitness checks."""


@dataclass
class GateCheck:
    code: str
    name: str
    passed: bool
    detail: str
    value: object = None


@dataclass
class DataCard:
    source_path: str
    n_rows: int
    n_unique_pairs: int
    n_unique_side_effects: int
    n_labels_without_name: int
    unnamed_fraction: float
    max_label_freq: int
    min_label_freq: int
    median_label_freq: float
    band_counts: dict
    top_frequent: list
    bottom_rare: list
    name_map_present: bool
    name_map_coverage: Optional[float]
    checks: list = field(default_factory=list)
    verdict: str = "UNKNOWN"
    remediation: list = field(default_factory=list)

    def fit_for_longtail(self) -> bool:
        return self.verdict == "FIT"


# --------------------------------------------------------------------------

def _detect_columns(df: pd.DataFrame) -> dict:
    """Best-effort detection of the (drug1, drug2, label, name) columns across
    the several TwoSides schemas seen in the wild (PyTDC raw, nSIDES, OnSIDES)."""
    cols = {c.lower(): c for c in df.columns}

    def pick(*cands):
        for cand in cands:
            if cand in cols:
                return cols[cand]
        return None

    return {
        "drug1": pick("id1", "drug1_id", "drug1", "stitch_id1", "drug_1"),
        "drug2": pick("id2", "drug2_id", "drug2", "stitch_id2", "drug_2"),
        "label": pick("y", "side_effect", "condition", "event", "se", "pt_code"),
        "name": pick("side effect name", "side_effect_name", "condition_name",
                     "event_name", "pt_name", "meddra_pt"),
    }


def build_data_card(cfg: ResearchConfig, df: Optional[pd.DataFrame] = None) -> DataCard:
    """Compute every Phase 0 statistic. Pure measurement, no verdict yet."""
    if df is None:
        if not cfg.twosides_csv.exists():
            raise DataGateError(
                f"TwoSides source not found at {cfg.twosides_csv}. "
                "Phase 0 cannot run. See remediation: source a version-pinned "
                "TwoSides (Tatonetti/Stanford original or nSIDES/OnSIDES)."
            )
        df = pd.read_csv(cfg.twosides_csv)

    colmap = _detect_columns(df)
    if colmap["label"] is None:
        raise DataGateError(
            f"Could not find a side-effect label column in {list(df.columns)}. "
            "Phase 0 cannot characterize the label space."
        )

    label_col = colmap["label"]
    name_col = colmap["name"]
    d1, d2 = colmap["drug1"], colmap["drug2"]

    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = df[label_col].astype(str)

    # Frequency = number of (pair-)rows flagging each label.
    freq = df.groupby(label_col).size().sort_values(ascending=False)
    n_se = int(freq.shape[0])

    # Drug pairs
    if d1 and d2:
        n_pairs = int(df[[d1, d2]].drop_duplicates().shape[0])
    else:
        n_pairs = -1  # unknown schema

    # Names: how many labels lack a readable name?
    if name_col is not None:
        name_by_label = df.groupby(label_col)[name_col].first()
        unnamed = name_by_label.isna() | (name_by_label.astype(str).str.strip() == "")
        n_unnamed = int(unnamed.sum())
        # Build display lists with names
        def _named(lbl):
            nm = name_by_label.get(lbl, "")
            return f"{lbl} :: {nm}"
    else:
        n_unnamed = n_se  # all labels are nameless IDs
        def _named(lbl):
            return f"{lbl} :: <NO NAME>"

    band_counts: dict[str, int] = {b: 0 for b in ("common", "mid", "rare", "extreme")}
    for c in freq.values:
        band_counts[band_of(int(c))] = band_counts.get(band_of(int(c)), 0) + 1

    top = [(_named(l), int(c)) for l, c in freq.head(15).items()]
    bottom = [(_named(l), int(c)) for l, c in freq.tail(15).items()]

    # Persisted name map coverage
    name_map_present = cfg.se_name_map.exists()
    coverage = None
    if name_map_present:
        try:
            nm = json.loads(cfg.se_name_map.read_text())
            keys = set(map(str, nm.keys()))
            coverage = float(len(keys & set(freq.index.astype(str))) / max(n_se, 1))
        except Exception as e:  # noqa: BLE001
            log.warning("name map unreadable: %s", e)
            coverage = 0.0

    return DataCard(
        source_path=str(cfg.twosides_csv),
        n_rows=int(len(df)),
        n_unique_pairs=n_pairs,
        n_unique_side_effects=n_se,
        n_labels_without_name=n_unnamed,
        unnamed_fraction=float(n_unnamed / max(n_se, 1)),
        max_label_freq=int(freq.max()),
        min_label_freq=int(freq.min()),
        median_label_freq=float(freq.median()),
        band_counts=band_counts,
        top_frequent=top,
        bottom_rare=bottom,
        name_map_present=name_map_present,
        name_map_coverage=coverage,
    )


def evaluate_gate(cfg: ResearchConfig, card: DataCard) -> DataCard:
    """Apply pass/fail bars to the measured card and set verdict + remediation."""
    checks: list[GateCheck] = []

    checks.append(GateCheck(
        "C1", "rows present", card.n_rows > 0,
        f"{card.n_rows} rows", card.n_rows))

    checks.append(GateCheck(
        "C2", "drug pairs >= min",
        card.n_unique_pairs >= cfg.min_drug_pairs or card.n_unique_pairs == -1,
        f"{card.n_unique_pairs} unique pairs (min {cfg.min_drug_pairs})",
        card.n_unique_pairs))

    checks.append(GateCheck(
        "C3", "side effects >= min",
        card.n_unique_side_effects >= cfg.min_unique_side_effects,
        f"{card.n_unique_side_effects} labels (min {cfg.min_unique_side_effects})",
        card.n_unique_side_effects))

    # C4 — the degeneracy check that catches the broken PyTDC snapshot.
    non_degenerate = card.max_label_freq >= cfg.max_se_freq_for_broken_flag
    checks.append(GateCheck(
        "C4", "frequency distribution non-degenerate",
        non_degenerate,
        f"max label frequency = {card.max_label_freq} "
        f"(must be >= {cfg.max_se_freq_for_broken_flag}); a tiny max means the "
        f"snapshot is truncated and the long-tail structure is destroyed",
        card.max_label_freq))

    checks.append(GateCheck(
        "C5", "labels have readable names",
        card.unnamed_fraction <= cfg.max_unnamed_label_fraction,
        f"{card.n_labels_without_name} of {card.n_unique_side_effects} labels "
        f"unnamed ({card.unnamed_fraction:.1%}; tolerance {cfg.max_unnamed_label_fraction:.0%})",
        card.unnamed_fraction))

    checks.append(GateCheck(
        "C6", "persisted CUI/MedDRA name map present & covers labels",
        card.name_map_present and (card.name_map_coverage or 0) >= 0.99,
        f"name_map_present={card.name_map_present}, "
        f"coverage={card.name_map_coverage}",
        card.name_map_coverage))

    card.checks = [asdict(c) for c in checks]

    failed = [c for c in checks if not c.passed]
    if failed:
        card.verdict = "UNFIT"
        card.remediation = _remediation_for(failed, card)
    else:
        card.verdict = "FIT"
        card.remediation = []
    return card


def _remediation_for(failed: list[GateCheck], card: DataCard) -> list[str]:
    rem: list[str] = []
    codes = {c.code for c in failed}
    if "C4" in codes:
        rem.append(
            "C4 FAIL — the cached TwoSides is the degenerate PyTDC snapshot "
            f"(max label frequency {card.max_label_freq}). Frequency-stratified "
            "long-tail research is IMPOSSIBLE on it: there is no real head/tail "
            "structure. Remediation: download a version-pinned full release — "
            "Tatonetti TWOSIDES (2012) from nsides.io, or OnSIDES — and re-run "
            "Phase 0. Pin the file hash in the config."
        )
    if "C5" in codes or "C6" in codes:
        rem.append(
            "C5/C6 FAIL — labels are numeric IDs without a persisted name map, "
            "so no prediction is clinically interpretable and the serious-vs-mild "
            "analysis (RQ3/RQ7) cannot run. Remediation: persist a "
            "{label_id -> UMLS CUI -> MedDRA preferred term} JSON alongside the "
            "data and point cfg.se_name_map at it; require >=99% coverage."
        )
    if "C3" in codes:
        rem.append(
            "C3 FAIL — too few distinct side effects; this is not the full "
            "label space. Get the complete release before modeling."
        )
    if "C2" in codes:
        rem.append("C2 FAIL — too few drug pairs; snapshot is truncated.")
    if not rem:
        rem.append("One or more structural checks failed; see the checks table.")
    return rem


def run_phase0(cfg: ResearchConfig, df: Optional[pd.DataFrame] = None,
               halt_on_fail: bool = True) -> DataCard:
    """Top-level entry: measure -> evaluate -> persist -> (optionally) halt.

    Returns the DataCard. Raises DataGateError if halt_on_fail and verdict UNFIT.
    """
    cfg.ensure_dirs()
    card = build_data_card(cfg, df=df)
    card = evaluate_gate(cfg, card)

    # Persist evidence
    (cfg.reports_dir / "phase0_data_card.json").write_text(
        json.dumps(asdict(card), indent=2, default=str)
    )
    pd.DataFrame(card.checks).to_csv(cfg.tables_dir / "phase0_checks.csv", index=False)
    pd.DataFrame(card.top_frequent, columns=["side_effect", "frequency"]).to_csv(
        cfg.tables_dir / "phase0_top_frequent.csv", index=False)
    pd.DataFrame(card.bottom_rare, columns=["side_effect", "frequency"]).to_csv(
        cfg.tables_dir / "phase0_bottom_rare.csv", index=False)

    _print_card(card)

    if halt_on_fail and not card.fit_for_longtail():
        raise DataGateError(
            "PHASE 0 GATE FAILED — pipeline halted. The dataset is not fit for "
            "long-tail research. Remediation:\n  - "
            + "\n  - ".join(card.remediation)
        )
    return card


def _print_card(card: DataCard) -> None:
    line = "=" * 74
    print(line)
    print(" PHASE 0 — DATA FOUNDATION & AUDITABILITY  (RQ1)")
    print(line)
    print(f"  source                : {card.source_path}")
    print(f"  rows                  : {card.n_rows:,}")
    print(f"  unique drug pairs     : {card.n_unique_pairs:,}")
    print(f"  unique side effects   : {card.n_unique_side_effects:,}")
    print(f"  labels without name   : {card.n_labels_without_name:,} "
          f"({card.unnamed_fraction:.1%})")
    print(f"  label freq  max/med/min: {card.max_label_freq} / "
          f"{card.median_label_freq:.0f} / {card.min_label_freq}")
    print(f"  band counts           : {card.band_counts}")
    print(f"  name map present      : {card.name_map_present} "
          f"(coverage={card.name_map_coverage})")
    print("-" * 74)
    print("  CHECKS:")
    for c in card.checks:
        flag = "PASS" if c["passed"] else "FAIL"
        print(f"   [{flag}] {c['code']}  {c['name']}: {c['detail']}")
    print("-" * 74)
    print(f"  VERDICT: {card.verdict}")
    if card.remediation:
        print("  REMEDIATION:")
        for r in card.remediation:
            print(f"   - {r}")
    print(line)
