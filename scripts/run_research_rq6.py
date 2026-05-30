#!/usr/bin/env python
"""RQ6 — disproportionality vs raw frequency, on the real TWOSIDES.

The audit's claim: raw frequency conflates statistical reliability with clinical
importance, and the correct tool for reliability is a disproportionality signal
(PRR/ROR/IC025), not a frequency cut. The ingested TWOSIDES already carries the
2x2 contingency (A,B,C,D) + PRR per (drug-pair, side-effect) association, so we
can settle this empirically.

For each association row we compute IC025 + a signal decision (vectorized).
Aggregated per side effect:
    total_frequency        = how many pair-rows flag it  (the "raw frequency")
    n_signal_pairs         = #pairs where it is a disproportionality SIGNAL
    max_ic025, max_prr     = strongest signal seen

The decisive cross-tab (RQ6 answer):
    Among side effects a >=200 FREQUENCY cut DELETES (frequency < 200), how many
    are nonetheless strong disproportionality SIGNALS in >=1 real pair? Those are
    real, statistically-supported signals that frequency filtering throws away.

Outputs:
    artifacts/research/tables/rq6_label_signals.csv
    artifacts/research/tables/rq6_freq_vs_signal_crosstab.csv
    artifacts/research/tables/rq6_deleted_but_signal_examples.csv

Run:
    python scripts/run_research_rq6.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research import disproportionality as dp  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq6")

FREQ_CUT = 200  # the legacy threshold under scrutiny


def aggregate_signals(cfg: ResearchConfig, chunksize: int = 4_000_000) -> pd.DataFrame:
    """Stream the clean CSV; per side-effect accumulate freq + signal stats.
    Cached to rq6_label_signals.csv so re-runs (e.g. for the report) are instant."""
    cache = cfg.tables_dir / "rq6_label_signals.csv"
    if cache.exists():
        log.info("rq6 signals cached -> %s", cache)
        return pd.read_csv(cache, dtype={"meddra_id": str})

    cut = cfg.disproportionality
    acc: dict[str, dict] = {}

    reader = pd.read_csv(cfg.twosides_csv, chunksize=chunksize,
                         usecols=["Y", "Side Effect Name", "A", "B", "C", "D"],
                         dtype={"Y": str, "Side Effect Name": str}, low_memory=False)
    n = 0
    for chunk in reader:
        chunk = chunk.dropna(subset=["Y", "A", "B", "C", "D"])
        # drop embedded source-header rows + coerce contingency cols to numeric
        chunk = chunk[chunk["Y"] != "condition_meddra_id"]
        for col in ("A", "B", "C", "D"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        chunk = chunk.dropna(subset=["A", "B", "C", "D"])
        a = chunk["A"].to_numpy(dtype=np.float64)
        b = chunk["B"].to_numpy(dtype=np.float64)
        c = chunk["C"].to_numpy(dtype=np.float64)
        d = chunk["D"].to_numpy(dtype=np.float64)
        sig = dp.signals_from_arrays(a, b, c, d, cut)
        chunk = chunk.assign(ic025=sig["ic025"], prr=sig["prr"],
                             is_signal=sig["is_signal"].astype(int))
        g = chunk.groupby("Y").agg(
            name=("Side Effect Name", "first"),
            frequency=("Y", "size"),
            n_signal_pairs=("is_signal", "sum"),
            max_ic025=("ic025", "max"),
            max_prr=("prr", "max"),
        )
        for y, row in g.iterrows():
            if y not in acc:
                acc[y] = {"name": row["name"], "frequency": 0,
                          "n_signal_pairs": 0, "max_ic025": -1e9, "max_prr": 0.0}
            acc[y]["frequency"] += int(row["frequency"])
            acc[y]["n_signal_pairs"] += int(row["n_signal_pairs"])
            acc[y]["max_ic025"] = max(acc[y]["max_ic025"], float(row["max_ic025"]))
            acc[y]["max_prr"] = max(acc[y]["max_prr"], float(row["max_prr"]))
        n += len(chunk)
        log.info("  streamed %d rows, %d labels", n, len(acc))

    df = pd.DataFrame([{"meddra_id": k, **v} for k, v in acc.items()])
    df = df.sort_values("frequency", ascending=False).reset_index(drop=True)
    df.to_csv(cfg.tables_dir / "rq6_label_signals.csv", index=False)
    return df


def main() -> int:
    cfg = ResearchConfig()
    cfg.ensure_dirs()

    sig = aggregate_signals(cfg)

    sig["deleted_by_freq_cut"] = sig["frequency"] < FREQ_CUT
    sig["is_signal_label"] = sig["n_signal_pairs"] > 0

    # The decisive 2x2: frequency-kept/deleted  x  has-signal/no-signal
    ct = pd.crosstab(
        sig["deleted_by_freq_cut"].map({True: "freq<200 (DELETED)", False: "freq>=200 (kept)"}),
        sig["is_signal_label"].map({True: "has signal", False: "no signal"}),
    )
    ct.to_csv(cfg.tables_dir / "rq6_freq_vs_signal_crosstab.csv")

    deleted_but_signal = sig[sig["deleted_by_freq_cut"] & sig["is_signal_label"]]
    n_deleted_but_signal = int(len(deleted_but_signal))
    n_deleted = int(sig["deleted_by_freq_cut"].sum())

    # strongest examples: rare (deleted) yet very high IC025
    examples = (deleted_but_signal.sort_values("max_ic025", ascending=False)
                .head(20)[["name", "frequency", "n_signal_pairs", "max_ic025", "max_prr"]])
    examples.to_csv(cfg.tables_dir / "rq6_deleted_but_signal_examples.csv", index=False)

    print("\n" + "=" * 74)
    print(" RQ6 — DISPROPORTIONALITY vs RAW FREQUENCY (real TWOSIDES)")
    print("=" * 74)
    print(ct.to_string())
    print(f"\n  side effects a >=200 freq-cut DELETES        : {n_deleted:,}")
    print(f"  of those, strong disproportionality SIGNALS  : {n_deleted_but_signal:,} "
          f"({100*n_deleted_but_signal/max(n_deleted,1):.1f}% of deleted)")
    print("\n  Rare-but-strong signals a frequency cut throws away (top by IC025):")
    for _, e in examples.head(15).iterrows():
        print(f"    freq={int(e['frequency']):>4}  IC025={e['max_ic025']:6.2f}  "
              f"PRR={e['max_prr']:8.1f}  {e['name']}")

    save_answer(new_answer(
        "RQ6",
        experiment="scripts/run_research_rq6.py -> signals_from_arrays over all "
                   "42.9M (pair,SE) contingency rows; aggregate per side effect; "
                   "cross-tab frequency-deletion x disproportionality-signal",
        metrics=["n_signal_pairs", "max_ic025", "max_prr",
                 "deleted_but_signal_count"],
        key_results={
            "labels_deleted_by_freq200": n_deleted,
            "deleted_but_strong_signal": n_deleted_but_signal,
            "pct_of_deleted_that_are_signals": round(
                100 * n_deleted_but_signal / max(n_deleted, 1), 1),
        },
        evidence_artifacts=[
            str(cfg.tables_dir / "rq6_freq_vs_signal_crosstab.csv"),
            str(cfg.tables_dir / "rq6_deleted_but_signal_examples.csv"),
        ],
        answer=(
            f"Of the {n_deleted:,} side effects a >=200 frequency cut deletes, "
            f"{n_deleted_but_signal:,} are strong disproportionality SIGNALS "
            f"(PRR>=2, IC025>0, A>=3) in >=1 real drug pair. Frequency filtering "
            "therefore discards statistically-supported signals that "
            "disproportionality keeps -- it is the scientifically weaker inclusion "
            "rule. The defensible rule combines a disproportionality signal "
            "(reliability) with severity weighting (importance)."),
        limitations="TWOSIDES is FAERS-derived (confounding-by-indication, "
                    "reporting bias); a signal is evidence of disproportionate "
                    "reporting, not proven causation. IC025 here uses the BCPNN "
                    "shrinkage approximation.",
        next_step="RQ5: train the long-tail model on the full (signal-inclusive) "
                  "label set and compare to the threshold baseline per band.",
    ), cfg.reports_dir)
    print("\nRQ6 answer saved. Run scripts/build_thesis_report.py to assemble "
          "the cumulative report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
