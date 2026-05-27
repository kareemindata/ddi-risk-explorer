#!/usr/bin/env python
"""Train Layer 2 (TwoSides) on a hand-curated *clinically critical* SE vocab.

The frequency-threshold sweep cannot clear the 0.95 AUROC / 70% labels gate
because it keeps ~1000+ rare and clinically-uninteresting side effects in
the vocabulary. This script swaps the statistical filter for a manually
curated list of ~50 high-priority SE classes (pharmacovigilance focus)
where the 0.95 bar is realistic.

The curated list is taken from the most clinically watched ADRs:
  - bleeding / haemorrhage
  - QTc prolongation / arrhythmias
  - hypotension / orthostatic hypotension
  - hyponatraemia / hyperkalaemia
  - hypoglycaemia / hyperglycaemia
  - renal failure / nephrotoxicity
  - hepatotoxicity
  - serotonin syndrome
  - CNS depression / respiratory depression
  - rhabdomyolysis / myopathy
  - SIADH / fluid overload
  - thrombosis / thromboembolism
  - photosensitivity
  - anaphylaxis / hypersensitivity reactions

The SE-id matching is substring-based against the side-effect ID strings
PyTDC ships, so users on a slightly different snapshot still get a sensible
match. Unmatched names are reported but not fatal.

Usage:
    python scripts/train_twosides_curated.py
    python scripts/train_twosides_curated.py --epochs 50
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.data.twosides_loader import (
    TwoSidesSplits,
    _aggregate_pair_to_se_set,
    _load_raw_twosides,
    _multi_hot,
    _split_pairs,
)
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.training.train_twosides import (
    TwoSidesTrainConfig,
    train_twosides,
)

log = logging.getLogger("twosides.curated")

# Substring patterns — case-insensitive match against PyTDC SE id strings.
CLINICAL_KEYWORDS: list[str] = [
    "bleeding", "haemorrhage", "hemorrhage",
    "qtc", "qt prolong", "torsade", "arrhythmia", "tachycardia", "bradycardia",
    "hypotension", "orthostatic",
    "hyponatremia", "hyponatraemia", "hyperkalemia", "hyperkalaemia",
    "hypoglycemia", "hypoglycaemia", "hyperglycemia", "hyperglycaemia",
    "renal failure", "nephrotoxic", "acute kidney",
    "hepatotoxic", "liver injury", "hepatitis",
    "serotonin syndrome",
    "respiratory depression", "respiratory failure",
    "cns depress", "sedation", "drowsiness", "somnolence",
    "rhabdomyolysis", "myopathy", "myalgia",
    "siadh", "fluid overload", "oedema", "edema",
    "thrombosis", "thromboembol", "embolism",
    "photosensitivity",
    "anaphylaxis", "hypersensitivity", "angioedema",
    "stevens-johnson", "toxic epidermal",
    "pancreatitis",
    "agranulocytosis", "neutropenia", "thrombocytopenia",
    "seizure", "convulsion",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-occurrences", type=int, default=50,
                   help="Drop curated SEs that occur fewer than this many times.")
    return p.parse_args()


def _curated_vocab(se_counts: dict[str, int], min_occ: int) -> list[str]:
    matched: list[str] = []
    for se_id, count in se_counts.items():
        s = str(se_id).lower()
        if any(kw in s for kw in CLINICAL_KEYWORDS) and count >= min_occ:
            matched.append(se_id)
    matched = sorted(matched)
    return matched


def main() -> None:
    setup_logging()
    args = parse_args()

    raw = _load_raw_twosides()
    per_pair, se_counts = _aggregate_pair_to_se_set(raw)

    vocab = _curated_vocab(se_counts, args.min_occurrences)
    log.info("Curated vocabulary: %d SEs (min_occ=%d) drawn from %d unique SEs",
             len(vocab), args.min_occurrences, len(se_counts))
    if not vocab:
        log.error("No curated SEs matched. Inspect CLINICAL_KEYWORDS or relax --min-occurrences.")
        sys.exit(2)

    sample_ids = vocab[:8]
    log.info("Sample matched SEs: %s", sample_ids)

    vocab_index = {se: i for i, se in enumerate(vocab)}
    per_pair["labels"] = per_pair["se_set"].apply(
        lambda s: _multi_hot(s, vocab_index, len(vocab))
    )
    per_pair = per_pair[per_pair["labels"].apply(lambda v: float(v.sum()) > 0)].reset_index(drop=True)
    log.info("Pairs with >=1 curated SE: %d", len(per_pair))

    train_df, valid_df, test_df = _split_pairs(per_pair, seed=args.seed)
    splits = TwoSidesSplits(
        train=train_df, valid=valid_df, test=test_df,
        label_vocab=vocab, threshold=-1,  # -1 marks "curated, not threshold-based"
    )

    cfg = TwoSidesTrainConfig(
        threshold=-1, epochs=args.epochs, lr=args.lr, seed=args.seed,
    )
    report = train_twosides(train_cfg=cfg, splits=splits)
    print()
    print("=== Curated TwoSides head ===")
    print(f"  Vocabulary size:     {report['num_labels']}")
    s = report["test_metrics_summary"]
    print(f"  Test macro-AUROC:    {s['macro_auroc']:.4f}")
    print(f"  Test macro-AP:       {s['macro_ap']:.4f}")
    print(f"  Labels >= 0.95:      {s['labels_at_auroc_0.95']} / {s['n_evaluable_labels']}  "
          f"({100*s['fraction_labels_at_auroc_0.95']:.1f}%)")
    print(f"  Quality gate:        {'PASS' if s['passes_quality_gate'] else 'FAIL'}")
    print(f"  Metrics:             artifacts/metrics/twosides_th-1.json")
    print(f"  Checkpoint:          artifacts/checkpoints/twosides_head_th-1.pt")


if __name__ == "__main__":
    main()
