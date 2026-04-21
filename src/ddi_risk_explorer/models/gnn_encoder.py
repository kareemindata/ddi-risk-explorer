"""GAT-based molecular graph encoder.

Takes a batched PyG graph and returns a per-graph embedding via global mean
pooling over the final atom representations.

Architecture:
  GATConv(node_features → hidden_dim, heads) × (num_layers - 1)
  GATConv(hidden_dim → embedding_dim, heads=1, concat=False)
  BatchNorm after each layer, ELU activation, dropout.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import BatchNorm, GATConv, global_mean_pool


class GNNEncoder(nn.Module):
    def __init__(
        self,
        node_features: int,
        hidden_dim: int,
        embedding_dim: int,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        assert num_layers >= 2, "num_layers must be ≥ 2"

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ELU()

        # Input projection layer
        self.convs.append(
            GATConv(node_features, hidden_dim // heads, heads=heads, dropout=dropout, add_self_loops=True)
        )
        self.bns.append(BatchNorm(hidden_dim))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout, add_self_loops=True)
            )
            self.bns.append(BatchNorm(hidden_dim))

        # Output layer — single head, produces clean embedding_dim
        self.convs.append(
            GATConv(hidden_dim, embedding_dim, heads=1, concat=False, dropout=dropout, add_self_loops=True)
        )
        self.bns.append(BatchNorm(embedding_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = self.act(x)
            x = self.dropout(x)
        return global_mean_pool(x, batch)
