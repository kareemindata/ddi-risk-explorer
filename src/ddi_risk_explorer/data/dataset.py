"""PyTorch Dataset for DDI molecular graph pairs."""

import logging
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from ..features.graphs import smiles_to_graph

log = logging.getLogger(__name__)


class DDIPairDataset(Dataset):
    """Yields (graph_a, graph_b, label) tuples for DDI classification.

    Labels are 0-indexed (original PyTDC labels are 1-indexed; we subtract 1).
    Invalid SMILES are silently dropped during __getitem__; the DataLoader
    collate_fn skips None entries so they never reach the model.
    """

    def __init__(self, df: pd.DataFrame, smiles_cache: Optional[dict] = None):
        self.df = df.reset_index(drop=True)
        self._cache: dict[str, Optional[Data]] = smiles_cache if smiles_cache is not None else {}

    def _get_graph(self, smiles: str) -> Optional[Data]:
        if smiles not in self._cache:
            self._cache[smiles] = smiles_to_graph(smiles)
        return self._cache[smiles]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        g1 = self._get_graph(row["Drug1"])
        g2 = self._get_graph(row["Drug2"])
        label = int(row["Y"]) - 1  # shift to 0-indexed
        return g1, g2, label


def collate_ddi(batch):
    """Collate function that filters out pairs where either SMILES failed to parse."""
    valid = [(g1, g2, lbl) for g1, g2, lbl in batch if g1 is not None and g2 is not None]
    if not valid:
        return None, None, None
    g1s, g2s, labels = zip(*valid)
    return Batch.from_data_list(list(g1s)), Batch.from_data_list(list(g2s)), torch.tensor(labels, dtype=torch.long)
