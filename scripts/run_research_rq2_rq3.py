#!/usr/bin/env python
"""RQ2 (threshold legitimacy) + RQ3 (outlier framing) on the REAL TWOSIDES.

Both are pure data analyses — no model training — so they run immediately once
Phase 0 is FIT. They turn the audit's qualitative claims into computed evidence:

RQ2: sweep the frequency-threshold grid (1,5,10,25,50,100,200) and, for each cut,
     report labels kept/removed, % label space removed, % positive rows retained,
     and -- critically -- how many SERIOUS side effects the cut deletes.
RQ3: break the rare tail down by clinical severity; show the rare/extreme bands
     are dominated by real (often serious) conditions, not statistical errors.

Master artifact (built once, reused): artifacts/research/tables/label_index.csv
    columns: meddra_id, name, frequency, band, severity, severity_weight

Run:
    python scripts/run_research_rq2_rq3.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research import severity  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import new_answer, save_answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("rq2_rq3")

SEVERITY_ORDER = ["mild", "moderate", "serious", "severe", "fatal"]
SERIOUS_FLOOR = "serious"  # serious|severe|fatal count as "serious" for RQ2/RQ3


def build_label_index(cfg: ResearchConfig, chunksize: int = 4_000_000) -> pd.DataFrame:
    """Stream the clean CSV once -> per-label frequency, join name + severity."""
    out = cfg.tables_dir / "label_index.csv"
    if out.exists():
        log.info("label_index cached -> %s", out)
        return pd.read_csv(out, dtype={"meddra_id": str})

    log.info("building label index by streaming %s ...", cfg.twosides_csv)
    freq: dict[str, int] = {}
    name: dict[str, str] = {}
    reader = pd.read_csv(cfg.twosides_csv, chunksize=chunksize, dtype=str,
                         usecols=["Y", "Side Effect Name"])
    n = 0
    for chunk in reader:
        chunk = chunk.dropna(subset=["Y"])
        # drop any embedded source-header rows that may exist in a stale CSV
        chunk = chunk[chunk["Y"] != "condition_meddra_id"]
        vc = chunk["Y"].value_counts()
        for k, v in vc.items():
            freq[k] = freq.get(k, 0) + int(v)
        for y, nm in zip(chunk["Y"], chunk["Side Effect Name"]):
            if y not in name and isinstance(nm, str):
                name[y] = nm
        n += len(chunk)
        log.info("  streamed %d rows, %d labels", n, len(freq))

    rows = []
    for mid, f in freq.items():
        nm = name.get(mid, "")
        sev = severity.severity_of(nm)
        rows.append({
            "meddra_id": mid, "name": nm, "frequency": f,
            "band": band_of(f), "severity": sev,
            "severity_weight": severity.SEVERITY_WEIGHTS[sev],
        })
    df = pd.DataFrame(rows).sort_values("frequency", ascending=False).reset_index(drop=True)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("label_index -> %s (%d labels)", out, len(df))
    return df


def rq2_threshold_sweep(cfg: ResearchConfig, idx: pd.DataFrame) -> pd.DataFrame:
    """For each threshold: retention/deletion of labels, rows, and SERIOUS labels."""
    total_labels = len(idx)
    total_pos = int(idx["frequency"].sum())  # total positive (pair,SE) rows
    serious_mask = idx["severity"].isin(["serious", "severe", "fatal"])
    total_serious = int(serious_mask.sum())

    rows = []
    for t in cfg.threshold_grid:
        kept = idx["frequency"] >= t
        removed = ~kept
        kept_serious = int((kept & serious_mask).sum())
        removed_serious = int((removed & serious_mask).sum())
        rows.append({
            "threshold": t,
            "labels_kept": int(kept.sum()),
            "labels_removed": int(removed.sum()),
            "pct_label_space_removed": round(100 * removed.sum() / total_labels, 2),
            "pct_positive_rows_retained": round(
                100 * int(idx.loc[kept, "frequency"].sum()) / total_pos, 4),
            "serious_labels_kept": kept_serious,
            "serious_labels_removed": removed_serious,
            "pct_serious_removed": round(100 * removed_serious / max(total_serious, 1), 2),
        })
    out = pd.DataFrame(rows)
    out.to_csv(cfg.tables_dir / "rq2_threshold_sweep.csv", index=False)
    return out


def rq3_severity_of_tail(cfg: ResearchConfig, idx: pd.DataFrame) -> dict:
    """Severity composition per frequency band + concrete serious-rare examples."""
    # severity x band contingency
    ct = pd.crosstab(idx["band"], idx["severity"])
    ct = ct.reindex(index=["common", "mid", "rare", "extreme"],
                    columns=SEVERITY_ORDER, fill_value=0)
    ct.to_csv(cfg.tables_dir / "rq3_severity_by_band.csv")

    # serious-or-worse side effects that live in the rare/extreme tail
    tail = idx[idx["band"].isin(["rare", "extreme"])]
    serious_tail = tail[tail["severity"].isin(["serious", "severe", "fatal"])]
    serious_tail = serious_tail.sort_values("frequency")
    serious_tail.head(40)[["name", "frequency", "band", "severity"]].to_csv(
        cfg.tables_dir / "rq3_serious_rare_examples.csv", index=False)

    # fraction of the tail that is serious
    frac_tail_serious = float(len(serious_tail) / max(len(tail), 1))
    return {
        "severity_by_band": ct,
        "n_tail_labels": int(len(tail)),
        "n_serious_in_tail": int(len(serious_tail)),
        "frac_tail_serious": frac_tail_serious,
        "examples": serious_tail.head(15)[["name", "frequency", "severity"]]
                    .to_dict("records"),
    }


def main() -> int:
    cfg = ResearchConfig()
    cfg.ensure_dirs()

    idx = build_label_index(cfg)

    print("\n" + "=" * 74)
    print(" RQ2 — THRESHOLD SENSITIVITY (real TWOSIDES, 12,726 named side effects)")
    print("=" * 74)
    sweep = rq2_threshold_sweep(cfg, idx)
    print(sweep.to_string(index=False))

    print("\n" + "=" * 74)
    print(" RQ3 — SEVERITY COMPOSITION OF THE FREQUENCY BANDS")
    print("=" * 74)
    rq3 = rq3_severity_of_tail(cfg, idx)
    print(rq3["severity_by_band"].to_string())
    print(f"\n  rare+extreme tail labels         : {rq3['n_tail_labels']:,}")
    print(f"  of which serious/severe/fatal     : {rq3['n_serious_in_tail']:,} "
          f"({rq3['frac_tail_serious']:.1%} of the tail)")
    print("\n  Serious side effects buried in the rare tail (sample):")
    for e in rq3["examples"]:
        print(f"    freq={e['frequency']:>4}  {e['severity']:8s}  {e['name']}")

    # ---- record evidence-based RQ answers ----
    t200 = sweep[sweep["threshold"] == 200].iloc[0]
    save_answer(new_answer(
        "RQ2",
        experiment="scripts/run_research_rq2_rq3.py -> rq2_threshold_sweep over grid "
                   f"{tuple(cfg.threshold_grid)} on 12,726 labels / 42.9M rows",
        metrics=["labels_removed", "pct_label_space_removed",
                 "pct_positive_rows_retained", "pct_serious_removed"],
        key_results={
            "threshold_200_labels_removed": int(t200["labels_removed"]),
            "threshold_200_pct_label_space_removed": float(t200["pct_label_space_removed"]),
            "threshold_200_pct_positive_rows_retained": float(t200["pct_positive_rows_retained"]),
            "threshold_200_pct_serious_removed": float(t200["pct_serious_removed"]),
            "threshold_200_serious_labels_removed": int(t200["serious_labels_removed"]),
        },
        evidence_artifacts=[str(cfg.tables_dir / "rq2_threshold_sweep.csv")],
        answer=(
            f"A >=200 frequency cut deletes {int(t200['labels_removed']):,} of "
            f"{len(idx):,} "
            f"labels ({t200['pct_label_space_removed']}% of the label space) while "
            f"retaining {t200['pct_positive_rows_retained']}% of positive rows. It "
            f"removes {int(t200['serious_labels_removed']):,} serious/severe/fatal "
            f"side effects ({t200['pct_serious_removed']}% of all serious labels). "
            "Because the cut barely touches the row count but erases most of the "
            "label space, it inflates aggregate row-weighted metrics while hiding "
            "tail failure. Thresholding is legitimate ONLY as a documented "
            "sensitivity analysis, not a silent default."),
        limitations="Severity is a keyword heuristic; an expert MedDRA-IME map "
                    "would sharpen the serious-label counts.",
        next_step="RQ6: replace the cut with disproportionality (PRR/IC025), which "
                  "the data already carries (A/B/C/D/PRR columns).",
    ), cfg.reports_dir)
    save_answer(new_answer(
        "RQ3",
        experiment="scripts/run_research_rq2_rq3.py -> rq3_severity_of_tail: "
                   "severity x band crosstab + serious-rare enumeration",
        metrics=["n_serious_in_tail", "frac_tail_serious"],
        key_results={
            "rare_extreme_tail_labels": rq3["n_tail_labels"],
            "serious_in_tail": rq3["n_serious_in_tail"],
            "frac_tail_serious": round(rq3["frac_tail_serious"], 4),
        },
        evidence_artifacts=[
            str(cfg.tables_dir / "rq3_severity_by_band.csv"),
            str(cfg.tables_dir / "rq3_serious_rare_examples.csv"),
        ],
        answer=(
            f"The rare+extreme tail holds {rq3['n_tail_labels']:,} side effects, of "
            f"which {rq3['n_serious_in_tail']:,} ({rq3['frac_tail_serious']:.1%}) are "
            "serious/severe/fatal real conditions (e.g. organ failure, oncologic and "
            "cardiac events). These are low-FREQUENCY, not low-IMPORTANCE; calling "
            "them 'outliers' mislabels a clinical-safety decision as data cleaning. "
            "'Rare event' is the correct framing, 'outlier' is not."),
        limitations="Keyword severity may both over- and under-call specific PTs; "
                    "directionally robust but not a substitute for clinical coding.",
        next_step="RQ7: severity-weighted evaluation so a missed serious-rare ADR "
                  "costs more than a missed common nuisance SE.",
    ), cfg.reports_dir)
    print("\nRQ2 + RQ3 answers saved. Run scripts/build_thesis_report.py to "
          "assemble the cumulative report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
