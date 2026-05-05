#!/usr/bin/env python
"""Download and validate the DrugBank DDI dataset.

Usage:
    python scripts/prepare_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
from src.ddi_risk_explorer.data.loaders import load_drugbank_ddi
from src.ddi_risk_explorer.data.label_map import LABEL_MAP, NUM_CLASSES
from src.ddi_risk_explorer.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)


def main():
    log.info("=== DDI Data Preparation ===")

    splits = load_drugbank_ddi()
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    total = len(train) + len(valid) + len(test)

    log.info("Dataset loaded successfully.")
    log.info("  Train: %d pairs", len(train))
    log.info("  Valid: %d pairs", len(valid))
    log.info("  Test:  %d pairs", len(test))
    log.info("  Total: %d pairs", total)
    log.info("  Classes: %d", NUM_CLASSES)

    all_labels = sorted(set(train["Y"].tolist() + valid["Y"].tolist() + test["Y"].tolist()))
    missing = [c for c in LABEL_MAP if c not in all_labels]
    if missing:
        log.warning("Labels present in label map but not in data: %s", missing)
    else:
        log.info("  All %d label IDs present in dataset.", NUM_CLASSES)

    # Check for obviously bad SMILES (very short strings)
    for split_name, df in [("train", train), ("valid", valid), ("test", test)]:
        short = ((df["Drug1"].str.len() < 2) | (df["Drug2"].str.len() < 2)).sum()
        if short > 0:
            log.warning("  %s: %d rows with suspiciously short SMILES", split_name, short)

    log.info("Data validation complete. Ready to train.")


if __name__ == "__main__":
    main()
