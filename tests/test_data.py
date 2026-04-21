"""Tests for data loading and dataset utilities."""

import pytest
import pandas as pd
import torch


def test_label_map_completeness():
    from src.ddi_risk_explorer.data.label_map import LABEL_MAP, NUM_CLASSES
    assert NUM_CLASSES == 86
    assert len(LABEL_MAP) == 86
    assert all(isinstance(k, int) for k in LABEL_MAP)
    assert all(1 <= k <= 86 for k in LABEL_MAP)


def test_get_label_text_substitution():
    from src.ddi_risk_explorer.data.label_map import get_label_text
    text = get_label_text(49, "Aspirin", "Warfarin")
    assert "Aspirin" in text
    assert "Warfarin" in text
    assert "#Drug" not in text


def test_get_label_text_unknown():
    from src.ddi_risk_explorer.data.label_map import get_label_text
    text = get_label_text(999)
    assert "999" in text


def test_ddi_pair_dataset_basic():
    from src.ddi_risk_explorer.data.dataset import DDIPairDataset
    df = pd.DataFrame({
        "Drug1": ["CC(=O)Oc1ccccc1C(=O)O", "CCO"],
        "Drug2": ["CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
        "Y": [47, 73],
    })
    ds = DDIPairDataset(df)
    assert len(ds) == 2
    g1, g2, label = ds[0]
    assert g1 is not None
    assert g2 is not None
    assert label == 46  # 0-indexed: 47 - 1


def test_ddi_pair_dataset_invalid_smiles():
    from src.ddi_risk_explorer.data.dataset import DDIPairDataset
    df = pd.DataFrame({
        "Drug1": ["NOT_VALID"],
        "Drug2": ["CCO"],
        "Y": [1],
    })
    ds = DDIPairDataset(df)
    g1, g2, label = ds[0]
    assert g1 is None  # invalid SMILES returns None


def test_collate_ddi_filters_none():
    from src.ddi_risk_explorer.data.dataset import DDIPairDataset, collate_ddi
    from torch.utils.data import DataLoader

    df = pd.DataFrame({
        "Drug1": ["CC(=O)Oc1ccccc1C(=O)O", "INVALID_XYZ"],
        "Drug2": ["CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "CCO"],
        "Y": [47, 73],
    })
    ds = DDIPairDataset(df)
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_ddi)
    batch = next(iter(loader))
    g1, g2, labels = batch
    # Only 1 valid pair should survive
    assert labels is not None
    assert labels.shape[0] == 1
