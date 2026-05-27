"""Full DDI prediction model (v2).

Two SMILES inputs -> shared edge-aware GINE encoder -> per-atom embeddings
-> co-attention pair head -> 86-class logits.

The encoder is shared between Drug A and Drug B (weight tying), reflecting
the prior that a drug's molecular representation does not depend on which
slot it fills.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from ..features.graphs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from .gnn_encoder import GNNEncoder
from .pair_classifier import CoAttentionPairHead, PairClassifier


class DDIModel(nn.Module):
    def __init__(
        self,
        node_features: int = NODE_FEATURE_DIM,
        edge_features: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        num_classes: int = 86,
        num_layers: int = 4,
        dropout: float = 0.2,
        head: str = "co_attention",
        readout: str = "multi",
        use_edge_features: bool = True,
        co_attention_pool: str = "mean",
    ):
        super().__init__()
        self.head_kind = head
        self.use_edge_features = use_edge_features
        self.encoder = GNNEncoder(
            node_features=node_features,
            edge_features=edge_features,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
            readout=readout,
        )
        if head == "co_attention":
            self.head = CoAttentionPairHead(
                node_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                dropout=dropout,
                pool_mode=co_attention_pool,
            )
        elif head == "concat":
            self.head = PairClassifier(
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown head: {head!r}")

    def _node_emb(self, batch: Batch) -> torch.Tensor:
        edge_attr = batch.edge_attr
        if not self.use_edge_features and edge_attr is not None:
            edge_attr = torch.zeros_like(edge_attr)
        return self.encoder(batch.x, batch.edge_index, edge_attr)

    def forward(self, batch_a: Batch, batch_b: Batch) -> torch.Tensor:
        node_a = self._node_emb(batch_a)
        node_b = self._node_emb(batch_b)
        if self.head_kind == "co_attention":
            return self.head(node_a, batch_a.batch, node_b, batch_b.batch)
        # concat head: pool first
        emb_a = self.encoder.pool(node_a, batch_a.batch)
        emb_b = self.encoder.pool(node_b, batch_b.batch)
        return self.head(emb_a, emb_b)

    def encode(self, batch: Batch) -> torch.Tensor:
        """Return a pooled drug embedding (for retrieval / probing)."""
        node = self._node_emb(batch)
        return self.encoder.pool(node, batch.batch)
