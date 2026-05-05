"""PyTorch Dataset for TwoSides multi-label drug-pair classification."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from ..features.graphs import smiles_to_graph

log = logging.getLogger(__name__)


class TwoSidesDataset(Dataset):
    """Yields (graph_a, graph_b, label_vector) tuples.

    label_vector is a (num_labels,) float tensor with 1.0 for each side
    effect flagged for this drug pair after threshold filtering.
    """

    def __init__(self, df: pd.DataFrame, smiles_cache: Optional[dict] = None):
        if "labels" not in df.columns:
            raise ValueError("DataFrame must contain a 'labels' column (multi-hot ndarray).")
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
        labels = torch.from_numpy(np.asarray(row["labels"], dtype=np.float32))
        return g1, g2, labels


def collate_twosides(batch):
    """Filter pairs whose SMILES failed to parse, then batch-collate."""
    valid = [(g1, g2, lbl) for g1, g2, lbl in batch if g1 is not None and g2 is not None]
    if not valid:
        return None, None, None
    g1s, g2s, labels = zip(*valid)
    return (
        Batch.from_data_list(list(g1s)),
        Batch.from_data_list(list(g2s)),
        torch.stack(list(labels), dim=0),
    )
