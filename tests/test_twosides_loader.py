"""Tests for the TwoSides loader's aggregation, filtering, and split logic."""

import numpy as np
import pandas as pd

from src.ddi_risk_explorer.data.twosides_loader import (
    _aggregate_pair_to_se_set,
    _build_label_vocab,
    _multi_hot,
    _split_pairs,
    load_twosides,
)


def _toy_raw() -> pd.DataFrame:
    """A miniature TwoSides-shaped DataFrame for offline testing."""
    return pd.DataFrame([
        {"Drug1": "CCO", "Drug2": "CC(=O)O", "Drug1_ID": "DB1", "Drug2_ID": "DB2", "Y": "se_a"},
        {"Drug1": "CCO", "Drug2": "CC(=O)O", "Drug1_ID": "DB1", "Drug2_ID": "DB2", "Y": "se_b"},
        {"Drug1": "CCO", "Drug2": "CCN",     "Drug1_ID": "DB1", "Drug2_ID": "DB3", "Y": "se_a"},
        {"Drug1": "CCN", "Drug2": "CC(=O)O", "Drug1_ID": "DB3", "Drug2_ID": "DB2", "Y": "se_a"},
        {"Drug1": "CCN", "Drug2": "CC(=O)O", "Drug1_ID": "DB3", "Drug2_ID": "DB2", "Y": "se_c"},
    ])


def test_aggregate_pair_collapses_rows_per_pair():
    raw = _toy_raw()
    per_pair, counts = _aggregate_pair_to_se_set(raw)
    assert len(per_pair) == 3  # 3 unique drug pairs
    pair = per_pair[(per_pair["Drug1_ID"] == "DB1") & (per_pair["Drug2_ID"] == "DB2")].iloc[0]
    assert pair["se_set"] == {"se_a", "se_b"}
    assert counts["se_a"] == 3
    assert counts["se_b"] == 1
    assert counts["se_c"] == 1


def test_label_vocab_filtering_threshold_3_keeps_only_se_a():
    raw = _toy_raw()
    _, counts = _aggregate_pair_to_se_set(raw)
    vocab = _build_label_vocab(counts, threshold=3)
    assert vocab == ["se_a"]


def test_label_vocab_filtering_threshold_1_keeps_all():
    raw = _toy_raw()
    _, counts = _aggregate_pair_to_se_set(raw)
    vocab = _build_label_vocab(counts, threshold=1)
    assert set(vocab) == {"se_a", "se_b", "se_c"}


def test_multi_hot_zero_for_filtered_se():
    vocab_index = {"se_a": 0, "se_b": 1}
    vec = _multi_hot({"se_a", "se_filtered"}, vocab_index, num_labels=2)
    assert vec.shape == (2,)
    assert vec[0] == 1.0
    assert vec[1] == 0.0


def test_pair_split_partitions_exactly_once():
    df = pd.DataFrame({"x": list(range(100))})
    train, valid, test = _split_pairs(df, train_frac=0.7, valid_frac=0.1, seed=0)
    total = len(train) + len(valid) + len(test)
    assert total == 100
    # disjoint
    s_train = set(train["x"])
    s_valid = set(valid["x"])
    s_test = set(test["x"])
    assert s_train.isdisjoint(s_valid)
    assert s_train.isdisjoint(s_test)
    assert s_valid.isdisjoint(s_test)


def test_load_twosides_offline_threshold_2():
    """End-to-end with the toy raw frame -- skips the PyTDC download."""
    splits = load_twosides(threshold=2, raw_df=_toy_raw(), seed=0)
    # se_a appears 3 times, se_b once, se_c once -> only se_a passes
    assert splits.label_vocab == ["se_a"]
    assert splits.threshold == 2
    # All three pairs flag se_a -> none should be dropped for empty-label-set
    total = len(splits.train) + len(splits.valid) + len(splits.test)
    assert total == 3


def test_load_twosides_drops_pairs_with_no_kept_labels():
    """At threshold=2, pairs whose only labels are se_b/se_c get dropped."""
    raw = pd.DataFrame([
        {"Drug1": "CCO", "Drug2": "CC(=O)O", "Drug1_ID": "DB1", "Drug2_ID": "DB2", "Y": "se_a"},
        {"Drug1": "CCO", "Drug2": "CC(=O)O", "Drug1_ID": "DB1", "Drug2_ID": "DB2", "Y": "se_a"},
        {"Drug1": "CCN", "Drug2": "CCO",     "Drug1_ID": "DB3", "Drug2_ID": "DB1", "Y": "se_b"},
    ])
    splits = load_twosides(threshold=2, raw_df=raw, seed=0)
    assert splits.label_vocab == ["se_a"]
    # The CCN-CCO pair only had se_b which is filtered out -> dropped
    total = len(splits.train) + len(splits.valid) + len(splits.test)
    assert total == 1
