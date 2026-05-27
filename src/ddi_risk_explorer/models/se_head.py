"""Multi-label side-effect head (Layer 2).

Sits on top of the existing GINE encoder's pooled drug embeddings to predict
TwoSides polypharmacy side effects as a multi-label classification problem.

The encoder is loaded from the trained DrugBank checkpoint and frozen — only
this head is trained. That keeps the 96.39% DrugBank top-1 untouched and
makes Layer 2 training cheap (~3 GB VRAM, ~10-15 min per threshold on a
RTX 3070).
"""

import torch
import torch.nn as nn

from ..features.graphs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from .gnn_encoder import GNNEncoder


class SideEffectHead(nn.Module):
    """Pair embedding -> per-side-effect logits.

    Input is the pair representation [a; b; |a-b|; a*b] over pooled drug
    embeddings — same fast head as the DrugBank concat baseline, just with a
    multi-label sigmoid output rather than a 86-way softmax.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_labels: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        in_dim = embedding_dim * 4
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels),
        )

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([emb_a, emb_b, (emb_a - emb_b).abs(), emb_a * emb_b], dim=-1)
        return self.net(pair)  # raw logits; BCEWithLogitsLoss handles sigmoid


class TwoSidesModel(nn.Module):
    """Frozen GINE encoder + trainable SE head.

    Construction is via `from_drugbank_checkpoint` which loads the trained
    DrugBank encoder weights and freezes them. The head is fresh and trains
    from scratch on TwoSides.
    """

    def __init__(
        self,
        encoder: GNNEncoder,
        num_labels: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = SideEffectHead(
            embedding_dim=embedding_dim,
            num_labels=num_labels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        """Override train() so frozen encoder stays in eval (BatchNorm stable)."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def _drug_emb(self, batch) -> torch.Tensor:
        node_emb = self.encoder(batch.x, batch.edge_index, batch.edge_attr)
        return self.encoder.pool(node_emb, batch.batch)

    def forward(self, batch_a, batch_b) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                emb_a = self._drug_emb(batch_a)
                emb_b = self._drug_emb(batch_b)
        else:
            emb_a = self._drug_emb(batch_a)
            emb_b = self._drug_emb(batch_b)
        return self.head(emb_a, emb_b)

    @classmethod
    def from_drugbank_checkpoint(
        cls,
        checkpoint_path,
        num_labels: int,
        device: torch.device,
        freeze_encoder: bool = True,
    ) -> "TwoSidesModel":
        """Build a TwoSidesModel by loading the GINE encoder from a trained
        DrugBank checkpoint and dropping a fresh SE head on top."""
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        cfg = ckpt.get("model_config", {})
        embedding_dim = cfg.get("embedding_dim", 128)
        hidden_dim = cfg.get("hidden_dim", 256)
        num_layers = cfg.get("num_layers", 4)
        dropout = cfg.get("dropout", 0.2)

        encoder = GNNEncoder(
            node_features=cfg.get("node_features", NODE_FEATURE_DIM),
            edge_features=cfg.get("edge_features", EDGE_FEATURE_DIM),
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
            readout=cfg.get("readout", "multi"),
        )

        # Pull only the encoder.* weights from the DrugBank state dict
        full_state = ckpt["model_state_dict"]
        encoder_state = {
            k.removeprefix("encoder."): v
            for k, v in full_state.items()
            if k.startswith("encoder.")
        }
        missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
        if missing:
            raise RuntimeError(f"Encoder weights missing keys: {missing}")
        if unexpected:
            raise RuntimeError(f"Encoder weights have unexpected keys: {unexpected}")

        model = cls(
            encoder=encoder,
            num_labels=num_labels,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            freeze_encoder=freeze_encoder,
        ).to(device)
        return model
