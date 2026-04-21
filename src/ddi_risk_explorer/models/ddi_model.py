"""Full DDI prediction model.

Two SMILES inputs → shared GNN encoder → pair embedding → MLP classifier → 86-class logits.

The encoder is shared (weights tied for Drug A and Drug B), which encodes the
reasonable prior that each drug's molecular representation is independent of
which role (A or B) it plays.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from .gnn_encoder import GNNEncoder
from .pair_classifier import PairClassifier


class DDIModel(nn.Module):
    def __init__(
        self,
        node_features: int = 62,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        num_classes: int = 86,
        num_layers: int = 3,
        gat_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = GNNEncoder(
            node_features=node_features,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            heads=gat_heads,
            dropout=dropout,
        )
        self.classifier = PairClassifier(
            input_dim=embedding_dim * 2,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, batch_a: Batch, batch_b: Batch) -> torch.Tensor:
        emb_a = self.encoder(batch_a.x, batch_a.edge_index, batch_a.batch)
        emb_b = self.encoder(batch_b.x, batch_b.edge_index, batch_b.batch)
        pair = torch.cat([emb_a, emb_b], dim=-1)
        return self.classifier(pair)

    def encode(self, batch: Batch) -> torch.Tensor:
        """Return drug embedding for a single batched molecular graph."""
        return self.encoder(batch.x, batch.edge_index, batch.batch)
