"""Edge-aware molecular graph encoder (v2).

Replaces the v1 GAT encoder (which ignored bond features) with GINEConv,
which consumes edge_attr at every message-passing step. Final readout is
the concatenation of mean + max + sum global pools, which empirically
outperforms mean-only on molecular property tasks.

Returns per-atom node embeddings (not pre-pooled) so downstream pair
heads can do co-attention. A separate `pool` method gives the pooled
graph-level embedding when the caller does not need atom granularity.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import (
    BatchNorm,
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)


def _build_gine_layer(in_dim: int, out_dim: int, edge_dim: int) -> GINEConv:
    """A GINEConv whose internal MLP maps in_dim -> out_dim."""
    mlp = nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ELU(),
        nn.Linear(out_dim, out_dim),
    )
    return GINEConv(nn=mlp, edge_dim=edge_dim, train_eps=True)


class GNNEncoder(nn.Module):
    def __init__(
        self,
        node_features: int,
        edge_features: int,
        hidden_dim: int,
        embedding_dim: int,
        num_layers: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        assert num_layers >= 2, "num_layers must be >= 2"

        self.dropout = nn.Dropout(dropout)
        self.act = nn.ELU()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.convs.append(_build_gine_layer(node_features, hidden_dim, edge_features))
        self.bns.append(BatchNorm(hidden_dim))

        for _ in range(num_layers - 2):
            self.convs.append(_build_gine_layer(hidden_dim, hidden_dim, edge_features))
            self.bns.append(BatchNorm(hidden_dim))

        self.convs.append(_build_gine_layer(hidden_dim, embedding_dim, edge_features))
        self.bns.append(BatchNorm(embedding_dim))

        # Project the 3x pooled vector back down to embedding_dim
        self.pool_proj = nn.Linear(embedding_dim * 3, embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-atom node embeddings (N_total, embedding_dim)."""
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = self.act(x)
            x = self.dropout(x)
        return x

    def pool(self, node_emb: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Mean+max+sum pool the node embeddings to a per-graph vector."""
        h = torch.cat(
            [
                global_mean_pool(node_emb, batch),
                global_max_pool(node_emb, batch),
                global_add_pool(node_emb, batch),
            ],
            dim=-1,
        )
        return self.pool_proj(h)
