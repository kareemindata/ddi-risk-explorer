"""DrugBank DDI dataset loading via PyTDC.

Returns pre-split DataFrames with columns:
  Drug1_ID, Drug1 (SMILES), Drug2_ID, Drug2 (SMILES), Y (int 1-86)

Splits are deterministic (fixed seed from PyTDC default).
"""

import logging
from typing import TypedDict

import pandas as pd

log = logging.getLogger(__name__)


class DDISplits(TypedDict):
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def load_drugbank_ddi() -> DDISplits:
    """Download (once) and return DrugBank DDI splits from TDC.

    First call downloads ~44 MB and caches under ~/.tdc/.
    Subsequent calls load from cache.
    """
    try:
        from tdc.multi_pred import DDI
    except ImportError as e:
        raise ImportError(
            "PyTDC is required. Install with: pip install pytdc"
        ) from e

    log.info("Loading DrugBank DDI from TDC (cached after first download)…")
    data = DDI(name="DrugBank")
    splits = data.get_split()

    train = _clean(splits["train"])
    valid = _clean(splits["valid"])
    test = _clean(splits["test"])

    log.info(
        "Loaded splits — train: %d, valid: %d, test: %d",
        len(train),
        len(valid),
        len(test),
    )
    return {"train": train, "valid": valid, "test": test}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Y"] = df["Y"].astype(int)
    df = df.dropna(subset=["Drug1", "Drug2"])
    df = df[df["Drug1"].str.strip() != ""]
    df = df[df["Drug2"].str.strip() != ""]
    return df.reset_index(drop=True)
