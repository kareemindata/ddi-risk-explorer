"""Frequency-stratified decoupled multi-label head (RQ5).

This is the modeling contribution: keep the FULL label space, but handle the
frequency imbalance with PARALLEL band-specific classifier heads on top of ONE
shared encoder representation — the "Decoupling" recipe (Kang et al. ICLR 2020)
adapted to multi-label DDI side effects.

Why parallel, not a sequential cascade:
    A sequential cascade (rare head consumes common head's output) compounds
    error. Here every head reads the SAME pooled pair representation in
    parallel; the only cross-band coupling is at INITIALIZATION (a rare head
    can be warm-started from the trained common head's weights — the operator's
    "use the weight of high-frequency data" insight), after which each head is
    fine-tuned with its own re-balancing loss so it does not merely inherit the
    head-class bias.

Label routing:
    Each label j is assigned to exactly one band (common/mid/rare/extreme) by
    its TRAIN frequency. At train time, each head only sees the columns of its
    band (its own BCE/ASL/DB loss over those columns). At inference, the full
    (B, L) logit vector is reassembled by scattering each head's outputs back to
    their global column indices, so downstream evaluation is over the complete
    label space — nothing is hidden.

The shared encoder is the existing frozen GINE encoder (Layer 1), so Layer 1's
96% is untouched and this is cheap to train.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

log = logging.getLogger("research.models")

# Logit emitted for a label column no band head owns. sigmoid(-30) ~ 1e-13, so
# it ranks below every real prediction without being -inf.
UNCOVERED_LOGIT = -30.0


@dataclass
class BandSpec:
    name: str
    label_indices: list[int]   # global column indices owned by this band
    loss_name: str             # which RQ5 loss arm trains this head


class _PairHead(nn.Module):
    """Pair embedding -> logits over a band's labels. Same shape as the legacy
    SideEffectHead so a trained common head can warm-start a rarer one."""

    def __init__(self, embedding_dim: int, num_labels: int,
                 hidden_dim: int = 256, dropout: float = 0.2):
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
            nn.Linear(hidden_dim // 2, num_labels),
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.net(pair)


class FrequencyStratifiedHeads(nn.Module):
    """One shared encoder + N parallel band heads.

    Args:
        encoder: a GNNEncoder (frozen, from the DrugBank checkpoint).
        bands: ordered list of BandSpec (common -> extreme).
        total_labels: L, the full label-space size (for reassembly).
    """

    def __init__(self, encoder: nn.Module, bands: list[BandSpec],
                 total_labels: int, embedding_dim: int = 128,
                 hidden_dim: int = 256, dropout: float = 0.2,
                 freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.bands = bands
        self.total_labels = total_labels
        self.freeze_encoder = freeze_encoder

        self.heads = nn.ModuleDict({
            b.name: _PairHead(embedding_dim, len(b.label_indices), hidden_dim, dropout)
            for b in bands if len(b.label_indices) > 0
        })
        # register the global index map per band as a buffer for scatter
        for b in bands:
            if len(b.label_indices) > 0:
                self.register_buffer(
                    f"idx_{b.name}",
                    torch.tensor(b.label_indices, dtype=torch.long),
                    persistent=False,
                )
        # Which global columns any head is actually responsible for. A label
        # that no band claims (e.g. zero positives on train, so it matches no
        # frequency band) would otherwise be emitted as a constant score and
        # silently collected an AUROC of 0.5 at evaluation, as if the model had
        # guessed, when in fact it was never given the chance to predict it.
        covered = torch.zeros(total_labels, dtype=torch.bool)
        for b in bands:
            if len(b.label_indices) > 0:
                covered[torch.tensor(b.label_indices, dtype=torch.long)] = True
        self.register_buffer("covered", covered, persistent=False)
        if int((~covered).sum()) > 0:
            log.warning(
                "%d/%d labels are claimed by no band head and will be emitted "
                "as UNCOVERED_LOGIT. Exclude them via `covered_mask` before "
                "computing macro metrics, or they will be scored as chance.",
                int((~covered).sum()), total_labels,
            )

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    @property
    def covered_mask(self) -> torch.Tensor:
        """(L,) bool: columns an actual head predicts. Macro metrics should be
        computed over these columns only."""
        return self.covered

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def _pair_emb(self, batch_a, batch_b) -> torch.Tensor:
        def emb(batch):
            node = self.encoder(batch.x, batch.edge_index, batch.edge_attr)
            return self.encoder.pool(node, batch.batch)
        ctx = torch.no_grad() if self.freeze_encoder else _nullcontext()
        with ctx:
            ea, eb = emb(batch_a), emb(batch_b)
        return torch.cat([ea, eb, (ea - eb).abs(), ea * eb], dim=-1)

    def forward_bands(self, batch_a, batch_b) -> dict[str, torch.Tensor]:
        """Return per-band logits dict {band_name: (B, |band|)} — used at TRAIN
        time so each band computes its own re-balancing loss on its columns."""
        pair = self._pair_emb(batch_a, batch_b)
        return {name: head(pair) for name, head in self.heads.items()}

    def forward(self, batch_a, batch_b) -> torch.Tensor:
        """Reassemble the FULL (B, L) logit matrix from all band heads (INFER)."""
        pair = self._pair_emb(batch_a, batch_b)
        B = pair.shape[0]
        # Finite, not -inf: -inf survives sigmoid as a clean 0.0 but poisons any
        # downstream arithmetic that touches raw logits (a loss over the full
        # matrix, a temperature scaling, a mean) with NaN. UNCOVERED_LOGIT is
        # low enough to rank last everywhere while staying a real number.
        full = torch.full((B, self.total_labels), UNCOVERED_LOGIT, device=pair.device)
        for name, head in self.heads.items():
            logits = head(pair)                       # (B, |band|)
            idx = getattr(self, f"idx_{name}")        # (|band|,)
            full[:, idx] = logits
        return full

    # ---- transfer initialization (the operator's idea, done correctly) ----
    def warm_start_from(self, source_band: str, target_band: str,
                        reset_final_bias: bool = True) -> None:
        """Initialize the target (rarer) head from the trained source (common)
        head's weights — transferring the learned pair->SE mapping. The final
        Linear's out_features differ across bands, so only the SHARED trunk
        (every layer except the last Linear) is copied; the band-specific final
        Linear is left fresh (and optionally its bias zeroed) so the classifier
        is RE-BALANCED for the tail rather than inheriting head-class bias
        (Decoupling, Kang et al. 2020).
        """
        src, tgt = self.heads[source_band], self.heads[target_band]
        src_layers = list(src.net)
        tgt_layers = list(tgt.net)
        # copy all but the final Linear (shared trunk has identical shapes)
        for i, (sl, tl) in enumerate(zip(src_layers[:-1], tgt_layers[:-1])):
            if isinstance(sl, nn.Linear) and isinstance(tl, nn.Linear) \
                    and sl.weight.shape == tl.weight.shape:
                tl.load_state_dict(sl.state_dict())
            elif isinstance(sl, nn.LayerNorm) and isinstance(tl, nn.LayerNorm):
                tl.load_state_dict(sl.state_dict())
        if reset_final_bias and isinstance(tgt_layers[-1], nn.Linear):
            nn.init.zeros_(tgt_layers[-1].bias)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def assign_bands(train_freq: dict[str, int], label_vocab: list[str],
                 band_edges: dict, loss_per_band: dict[str, str]) -> list[BandSpec]:
    """Build BandSpec list: route each label column to a band by train frequency.

    Args:
        train_freq: {label_id: positive_count_on_train}
        label_vocab: ordered list of label ids (column order)
        band_edges: config.FREQUENCY_BANDS {name: (lo, hi)}
        loss_per_band: {band_name: loss_arm} e.g.
            {"common":"bce", "mid":"db", "rare":"asl", "extreme":"asl"}
    """
    buckets: dict[str, list[int]] = {b: [] for b in band_edges}
    unassigned: list[int] = []
    for col, lbl in enumerate(label_vocab):
        c = int(train_freq.get(lbl, 0))
        for name, (lo, hi) in band_edges.items():
            if lo <= c < hi:
                buckets[name].append(col)
                break
        else:
            # No band matched. With the default edges this means c == 0: the
            # label never fires on train, so no head can learn it. Routing it
            # somewhere anyway would be dishonest -- it is reported instead, and
            # the model marks the column uncovered.
            unassigned.append(col)
    if unassigned:
        log.warning(
            "assign_bands: %d/%d labels matched no frequency band (train count "
            "outside %s). They are excluded from every head; exclude them from "
            "macro metrics too or they score as chance.",
            len(unassigned), len(label_vocab), dict(band_edges),
        )
    return [
        BandSpec(name=name, label_indices=cols,
                 loss_name=loss_per_band.get(name, "asl"))
        for name, cols in buckets.items()
    ]
