"""Models: molecular GNN encoder (GINE), enzyme-mechanism MLP, and fused DDI predictors."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool

from .graph import ATOM_DIM, BOND_DIM


class GNNEncoder(nn.Module):
    """GINE message passing over atom/bond graphs -> fixed drug embedding."""

    def __init__(self, hidden: int = 128, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.atom_enc = nn.Linear(ATOM_DIM, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=BOND_DIM, train_eps=True))
            # LayerNorm (per-node over features) -> NO batch statistics -> no transductive leak when the
            # train+test graphs are encoded in one batch (unlike BatchNorm).
            self.norms.append(nn.LayerNorm(hidden))
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden

    def forward(self, batch) -> torch.Tensor:
        x = self.atom_enc(batch.x)
        for conv, norm in zip(self.convs, self.norms):
            x = self.dropout(torch.relu(norm(conv(x, batch.edge_index, batch.edge_attr)))) + x
        return global_add_pool(x, batch.batch)               # (n_graphs, hidden)


def _pair(ea, eb):
    return torch.cat([ea, eb, ea * eb, (ea - eb).abs()], dim=-1)


class PairHead(nn.Module):
    def __init__(self, din, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * din, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, ea, eb):
        return self.net(_pair(ea, eb)).squeeze(-1)


class GNNDDI(nn.Module):
    """Structure model: GNN drug embeddings -> pair head."""

    def __init__(self, hidden=128, layers=3):
        super().__init__()
        self.enc = GNNEncoder(hidden, layers)
        self.head = PairHead(self.enc.out_dim, hidden)

    def embed_all(self, big_batch):
        return self.enc(big_batch)

    def forward(self, drug_emb, ia, ib):
        return self.head(drug_emb[ia], drug_emb[ib])


class EnzymeDDI(nn.Module):
    """Mechanism model: directional enzyme pair features -> MLP (no structure)."""

    def __init__(self, enz_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(enz_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, enz_feat):
        return self.net(enz_feat).squeeze(-1)


class FusedDDI(nn.Module):
    """GNN drug embeddings concatenated with directional enzyme pair features -> head."""

    def __init__(self, enz_dim, hidden=128, layers=3):
        super().__init__()
        self.enc = GNNEncoder(hidden, layers)
        d = self.enc.out_dim
        self.head = nn.Sequential(nn.Linear(4 * d + enz_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def embed_all(self, big_batch):
        return self.enc(big_batch)

    def forward(self, drug_emb, ia, ib, enz_feat):
        return self.head(torch.cat([_pair(drug_emb[ia], drug_emb[ib]), enz_feat], dim=-1)).squeeze(-1)
