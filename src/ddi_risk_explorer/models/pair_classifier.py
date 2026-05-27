"""Pair-interaction heads.

Two heads are provided:

* `PairClassifier` -- a simple [a; b; a*b; |a-b|] -> MLP head over the
  pooled drug embeddings. Useful as a fast baseline.

* `CoAttentionPairHead` -- a substructure-aware head (SSI-DDI inspired)
  that takes per-atom embeddings of both drugs and computes a learned
  bilinear attention matrix between them, then pools to a fixed vector
  before classification. This is the head that closes most of the
  remaining accuracy gap to SOTA on DrugBank DDI.
"""

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch


class PairClassifier(nn.Module):
    """Concat + difference + product head over pooled embeddings.

    Input dim per drug = embedding_dim. Pair vector = 4 * embedding_dim.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([emb_a, emb_b, emb_a * emb_b, (emb_a - emb_b).abs()], dim=-1)
        return self.net(pair)


class CoAttentionPairHead(nn.Module):
    """Bilinear co-attention between per-atom embeddings of the two drugs.

    For each drug pair, a bilinear attention matrix
        S = X_a @ W @ X_b^T   shape (N_a, N_b)
    is computed over the unpooled atom embeddings. Each drug then receives
    a context vector from the other drug via softmax over S, and the four
    representations [pool(X_a); pool(X_b); pool(ctx_a); pool(ctx_b)] are
    concatenated and classified.

    `pool_mode` controls how per-atom embeddings are summarized:

    * ``"mean"`` (default, matches v1.0 / SSI-DDI canonical design):
      simple masked-mean over atoms.
    * ``"multi"``: masked mean + max + sum concatenated and projected
      back to ``node_dim``. This matches the encoder's ``multi`` readout
      and is required for an apples-to-apples ablation against the
      concat head.
    """

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.2,
        pool_mode: str = "mean",
    ):
        super().__init__()
        assert pool_mode in {"mean", "multi"}, f"unknown pool_mode: {pool_mode}"
        self.pool_mode = pool_mode
        self.W = nn.Parameter(torch.empty(node_dim, node_dim))
        nn.init.xavier_uniform_(self.W)
        if pool_mode == "multi":
            # 3*node_dim (mean+max+sum) -> node_dim, matching encoder.pool
            self.multipool_proj = nn.Linear(node_dim * 3, node_dim)
        self.proj = nn.Linear(node_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    @staticmethod
    def _masked_mean(dense: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float().unsqueeze(-1)
        s = (dense * m).sum(dim=1)
        n = m.sum(dim=1).clamp(min=1.0)
        return s / n

    def _masked_multipool(self, dense: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean + max + sum pooled over atoms, masked, projected back to node_dim."""
        m = mask.float().unsqueeze(-1)
        # masked sum and mean
        s = (dense * m).sum(dim=1)
        n = m.sum(dim=1).clamp(min=1.0)
        mean_pool = s / n
        sum_pool = s
        # masked max -- set padding to -inf, then take max along atom axis
        neg_inf_mask = ~m.bool().expand_as(dense)
        masked = dense.masked_fill(neg_inf_mask, float("-inf"))
        max_pool = masked.max(dim=1).values
        # rows where ALL atoms are padding (max of all -inf) -> set to 0
        all_padding = (n.squeeze(-1) == 0)
        if all_padding.any():
            max_pool = torch.where(
                all_padding.unsqueeze(-1).expand_as(max_pool),
                torch.zeros_like(max_pool),
                max_pool,
            )
        cat = torch.cat([mean_pool, max_pool, sum_pool], dim=-1)
        return self.multipool_proj(cat)

    def _pool(self, dense: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pool_mode == "multi":
            return self._masked_multipool(dense, mask)
        return self._masked_mean(dense, mask)

    def forward(
        self,
        x_a: torch.Tensor,
        batch_a: torch.Tensor,
        x_b: torch.Tensor,
        batch_b: torch.Tensor,
    ) -> torch.Tensor:
        # (B, N_max_a, D), (B, N_max_b, D)
        dense_a, mask_a = to_dense_batch(x_a, batch_a)
        dense_b, mask_b = to_dense_batch(x_b, batch_b)

        # Bilinear attention scores (B, N_a, N_b)
        scores = torch.einsum("bid,de,bje->bij", dense_a, self.W, dense_b)

        # Mask padding positions
        joint_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        scores = scores.masked_fill(~joint_mask, float("-inf"))

        # Softmax over B's atoms for each atom in A, and vice versa
        attn_a_to_b = torch.softmax(scores, dim=2)
        attn_b_to_a = torch.softmax(scores.transpose(1, 2), dim=2)

        # Replace any all-mask rows (drugs with one atom paired against an
        # all-padding row) -- softmax over -inf gives nan. Zero them out.
        attn_a_to_b = torch.nan_to_num(attn_a_to_b, nan=0.0)
        attn_b_to_a = torch.nan_to_num(attn_b_to_a, nan=0.0)

        ctx_a = torch.bmm(attn_a_to_b, dense_b)  # (B, N_a, D) -- A attends to B
        ctx_b = torch.bmm(attn_b_to_a, dense_a)  # (B, N_b, D) -- B attends to A

        emb_a = self._pool(dense_a, mask_a)
        emb_b = self._pool(dense_b, mask_b)
        emb_a_ctx = self._pool(ctx_a, mask_a)
        emb_b_ctx = self._pool(ctx_b, mask_b)

        h = torch.cat(
            [self.proj(emb_a), self.proj(emb_b), self.proj(emb_a_ctx), self.proj(emb_b_ctx)],
            dim=-1,
        )
        return self.classifier(h)
