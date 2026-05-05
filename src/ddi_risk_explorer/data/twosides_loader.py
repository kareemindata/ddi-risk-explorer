"""TwoSides polypharmacy side-effect dataset loader (Layer 2).

TwoSides exposes drug-pair → polypharmacy side effects (multi-label task),
distinct from DrugBank's drug-pair → relation type (multi-class task).
Both are loaded via PyTDC.

We intentionally aggregate by drug pair so the task is multi-label
classification: given a (Drug1, Drug2) pair, predict the set of side effects
that are flagged in TwoSides. Side effects below a frequency threshold are
dropped (Decagon-style filtering); the threshold is a sweep parameter.

Returns per-pair multi-hot label vectors over the filtered side-effect
vocabulary plus a deterministic train/valid/test split that respects pair
identity (a pair appears in only one split).
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class TwoSidesSplits:
    train: pd.DataFrame  # columns: Drug1, Drug2, labels (np.ndarray of int)
    valid: pd.DataFrame
    test: pd.DataFrame
    label_vocab: list[str]  # ordered list of side-effect IDs kept after filtering
    threshold: int


def _load_raw_twosides() -> pd.DataFrame:
    # Reuse the resilient DDI importer from the DrugBank loader so PyTDC's
    # broken single-cell __init__ chain on some Python versions (e.g. 3.14)
    # does not block the TwoSides path.
    from .loaders import _import_tdc_ddi

    DDI = _import_tdc_ddi()
    log.info("Loading TwoSides via PyTDC (this triggers a one-time download)...")
    data = DDI(name="TWOSIDES")
    df = data.get_data()
    log.info("Raw TwoSides rows: %d | columns: %s", len(df), list(df.columns))
    return df


def _aggregate_pair_to_se_set(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate raw row-per-(pair, SE) into row-per-pair with set of SE labels.

    Raw schema (PyTDC TWOSIDES): Drug1, Drug2, Drug1_ID, Drug2_ID, Y where Y is
    the side-effect label (string or int code). Multiple rows per pair, one per
    flagged side effect.

    Returns:
        (per_pair_df, se_count_map)
        per_pair_df: columns Drug1, Drug2, Drug1_ID, Drug2_ID, se_set (set[str])
        se_count_map: side_effect_id -> total occurrence count
    """
    raw = raw.dropna(subset=["Drug1", "Drug2", "Y"]).copy()
    raw["Y"] = raw["Y"].astype(str)

    se_counts = raw["Y"].value_counts().to_dict()
    log.info(
        "Unique side effects in TwoSides: %d | most common: %s",
        len(se_counts),
        list(se_counts.items())[:5],
    )

    grouped = (
        raw.groupby(["Drug1", "Drug2", "Drug1_ID", "Drug2_ID"], sort=False)["Y"]
        .apply(set)
        .reset_index()
        .rename(columns={"Y": "se_set"})
    )
    log.info("Unique drug pairs: %d", len(grouped))
    return grouped, se_counts


def _build_label_vocab(se_counts: dict[str, int], threshold: int) -> list[str]:
    """Side-effect IDs that occur ≥threshold times across all pairs."""
    kept = sorted([se for se, c in se_counts.items() if c >= threshold])
    log.info("Threshold %d -> %d labels kept (out of %d)", threshold, len(kept), len(se_counts))
    return kept


def _multi_hot(se_set: set, vocab_index: dict[str, int], num_labels: int) -> np.ndarray:
    vec = np.zeros(num_labels, dtype=np.float32)
    for se in se_set:
        idx = vocab_index.get(se)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def _split_pairs(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    valid_frac: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random pair-level split (warm-pair: drugs may appear in any split, but
    a given pair is in exactly one split)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)

    n_train = int(round(len(idx) * train_frac))
    n_valid = int(round(len(idx) * valid_frac))

    train = df.iloc[idx[:n_train]].reset_index(drop=True)
    valid = df.iloc[idx[n_train : n_train + n_valid]].reset_index(drop=True)
    test = df.iloc[idx[n_train + n_valid :]].reset_index(drop=True)
    return train, valid, test


def load_twosides(
    threshold: int = 500,
    train_frac: float = 0.7,
    valid_frac: float = 0.1,
    seed: int = 42,
    raw_df: Optional[pd.DataFrame] = None,
) -> TwoSidesSplits:
    """Load and prepare the TwoSides multi-label DDI task.

    Args:
        threshold: minimum occurrence count for a side effect to be kept.
            Sweep over (200, 500, 1000, 2000) to find the densest threshold
            that meets the deployment quality bar.
        train_frac, valid_frac: split fractions; remainder is test.
        seed: deterministic shuffle seed.
        raw_df: pre-loaded TwoSides DataFrame (skips the PyTDC download).
            Useful for the sweep — avoids redownloading per threshold.
    """
    raw = raw_df if raw_df is not None else _load_raw_twosides()
    per_pair, se_counts = _aggregate_pair_to_se_set(raw)

    vocab = _build_label_vocab(se_counts, threshold)
    if not vocab:
        raise ValueError(
            f"Threshold {threshold} keeps zero side effects. "
            f"Maximum SE count in this dataset: {max(se_counts.values()) if se_counts else 0}"
        )
    vocab_index = {se: i for i, se in enumerate(vocab)}

    # Drop pairs whose side-effect set is empty after filtering — they carry
    # no learnable signal at this threshold.
    per_pair["labels"] = per_pair["se_set"].apply(
        lambda s: _multi_hot(s, vocab_index, len(vocab))
    )
    keep_mask = per_pair["labels"].apply(lambda v: float(v.sum()) > 0)
    per_pair = per_pair[keep_mask].reset_index(drop=True)
    log.info("Pairs with >=1 retained SE: %d", len(per_pair))

    train, valid, test = _split_pairs(per_pair, train_frac, valid_frac, seed)
    log.info(
        "TwoSides splits @ threshold=%d -- train: %d, valid: %d, test: %d, labels: %d",
        threshold, len(train), len(valid), len(test), len(vocab),
    )

    return TwoSidesSplits(
        train=train, valid=valid, test=test, label_vocab=vocab, threshold=threshold,
    )
