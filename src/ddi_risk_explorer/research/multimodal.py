"""Modality-aware multi-modal drug-pair model (full-data RQ5).

No drug is dropped. Each drug is represented by whichever modalities it has:
  * graph    : frozen GINE pooled embedding (graph-encodable small molecules only)
  * id       : learned RxNorm-id embedding (memorizes seen drugs)
  * name     : learned bag-of-name-tokens embedding (generalizes via shared tokens)
  * category : learned encodability-category embedding (small_molecule / inorganic /
               biologic / vaccine / combination / unmapped)
  * has_graph flag : an explicit missing-modality indicator

When a drug has no graph, the graph slot is zeroed and has_graph=0, so the model
learns to fall back on id/name/category. The same architecture serves every arm
by toggling which modalities are active:
  A/B (no graph) -> use_graph=False ; C/E (hybrid) -> all on ; D (graph-only) ->
  graph branch only, restricted to two-graph pairs.

Per forward step the model computes ALL drug representations once (cheap: ~1,916
drugs), then gathers the two drugs of each pair -> pair feature [r1,r2,|r1-r2|,
r1*r2] -> multi-label head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiModalDrugModel(nn.Module):
    def __init__(self, n_drugs: int, n_tokens: int, n_categories: int, n_labels: int,
                 graph_dim: int = 128, id_dim: int = 64, name_dim: int = 64,
                 cat_dim: int = 16, rep_dim: int = 128, hidden: int = 512,
                 dropout: float = 0.2,
                 use_graph: bool = True, use_id: bool = True,
                 use_name: bool = True, use_cat: bool = True):
        super().__init__()
        assert use_graph or use_id or use_name or use_cat, "need >=1 modality"
        self.use_graph, self.use_id = use_graph, use_id
        self.use_name, self.use_cat = use_name, use_cat

        if use_graph:
            self.graph_proj = nn.Linear(graph_dim, graph_dim)
        if use_id:
            self.id_emb = nn.Embedding(n_drugs, id_dim)
        if use_name:
            self.name_emb = nn.EmbeddingBag(n_tokens, name_dim, mode="mean")
        if use_cat:
            self.cat_emb = nn.Embedding(n_categories, cat_dim)

        in_dim = ((graph_dim + 1) if use_graph else 0) + (id_dim if use_id else 0) \
            + (name_dim if use_name else 0) + (cat_dim if use_cat else 0)
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, rep_dim), nn.LayerNorm(rep_dim), nn.ELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(rep_dim * 4, hidden), nn.LayerNorm(hidden), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_labels),
        )

    def drug_reps(self, feats: dict) -> torch.Tensor:
        """Compute (n_drugs, rep_dim) representations from the fixed per-drug inputs.
        feats: graph_emb(n,128), has_graph(n,1), id_idx(n,), name_input(flat),
               name_offsets(n,), cat_idx(n,)."""
        parts = []
        if self.use_graph:
            g = self.graph_proj(feats["graph_emb"]) * feats["has_graph"]  # zero when absent
            parts.append(torch.cat([g, feats["has_graph"]], dim=-1))
        if self.use_id:
            parts.append(self.id_emb(feats["id_idx"]))
        if self.use_name:
            parts.append(self.name_emb(feats["name_input"], feats["name_offsets"]))
        if self.use_cat:
            parts.append(self.cat_emb(feats["cat_idx"]))
        return self.fuse(torch.cat(parts, dim=-1))

    def forward(self, feats: dict, d1_idx: torch.Tensor, d2_idx: torch.Tensor):
        reps = self.drug_reps(feats)
        r1, r2 = reps[d1_idx], reps[d2_idx]
        pair = torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], dim=-1)
        return self.head(pair)


def build_drug_feature_tensors(rep_map, id_vocab, name_tokens_json, graph_emb_npz,
                               categories: list[str], device):
    """Assemble the fixed per-drug input tensors (order = id_vocab order).
    Returns (feats dict, drug_row_of: rxnorm_id -> int, n_tokens, n_categories)."""
    import json
    import numpy as np
    import pandas as pd

    ids = list(id_vocab.keys())
    n = len(ids)
    row_of = {rid: i for i, rid in enumerate(ids)}

    # graph embeddings (zeros where absent) + has_graph flag
    graph_dim = 128
    G = np.zeros((n, graph_dim), dtype=np.float32)
    has_g = np.zeros((n, 1), dtype=np.float32)
    if graph_emb_npz.exists():
        z = np.load(graph_emb_npz, allow_pickle=True)
        gmap = {str(k): v for k, v in zip(z["ids"], z["emb"])}
        for rid, i in row_of.items():
            if rid in gmap:
                G[i] = gmap[rid]; has_g[i, 0] = 1.0

    # name tokens -> EmbeddingBag flat input + offsets
    nt = json.loads(Path(name_tokens_json).read_text()) if isinstance(name_tokens_json, (str, Path)) else name_tokens_json
    tok_vocab = nt["token_vocab"]; drug_tokens = nt["drug_tokens"]
    flat, offsets = [], []
    for rid in ids:
        offsets.append(len(flat))
        toks = drug_tokens.get(rid, [tok_vocab.get("<unk>", 1)]) or [tok_vocab.get("<unk>", 1)]
        flat.extend(toks)

    # category index
    cat_index = {c: i for i, c in enumerate(categories)}
    cat_of = dict(zip(rep_map["rxnorm_id"], rep_map["fine_category"]))
    cat_idx = np.array([cat_index.get(cat_of.get(rid, ""), 0) for rid in ids], dtype=np.int64)

    feats = {
        "graph_emb": torch.tensor(G, device=device),
        "has_graph": torch.tensor(has_g, device=device),
        "id_idx": torch.arange(n, device=device),
        "name_input": torch.tensor(flat, dtype=torch.long, device=device),
        "name_offsets": torch.tensor(offsets, dtype=torch.long, device=device),
        "cat_idx": torch.tensor(cat_idx, device=device),
    }
    return feats, row_of, len(tok_vocab), len(categories)


class StratifiedMultiModalModel(nn.Module):
    """Shared multi-modal representation + PARALLEL frequency-band heads (Stage 3A).

    Identical drug representation to MultiModalDrugModel (graph + id + name +
    category + modality flags), but instead of ONE head over all labels, there
    are parallel band-specific heads (common / mid / rare / extreme). Every head
    reads the SAME shared pair representation in parallel -- this is decoupling
    (Kang et al. 2020), NOT a sequential cascade, so band errors do not compound.

    Train: each head computes its loss on its band's label columns only.
    Infer: the full (B, total_labels) logit matrix is reassembled by scattering
    each head's outputs back to their global columns (no label hidden).
    """

    def __init__(self, n_drugs: int, n_tokens: int, n_categories: int,
                 band_cols: dict, total_labels: int,
                 graph_dim: int = 128, id_dim: int = 64, name_dim: int = 64,
                 cat_dim: int = 16, rep_dim: int = 128, hidden: int = 512,
                 dropout: float = 0.2, use_graph: bool = True, use_id: bool = True,
                 use_name: bool = True, use_cat: bool = True):
        super().__init__()
        self.use_graph, self.use_id, self.use_name, self.use_cat = \
            use_graph, use_id, use_name, use_cat
        if use_graph:
            self.graph_proj = nn.Linear(graph_dim, graph_dim)
        if use_id:
            self.id_emb = nn.Embedding(n_drugs, id_dim)
        if use_name:
            self.name_emb = nn.EmbeddingBag(n_tokens, name_dim, mode="mean")
        if use_cat:
            self.cat_emb = nn.Embedding(n_categories, cat_dim)
        in_dim = ((graph_dim + 1) if use_graph else 0) + (id_dim if use_id else 0) \
            + (name_dim if use_name else 0) + (cat_dim if use_cat else 0)
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, rep_dim), nn.LayerNorm(rep_dim), nn.ELU(), nn.Dropout(dropout))

        self.total_labels = total_labels
        self.band_names = [b for b, c in band_cols.items() if len(c) > 0]
        self.heads = nn.ModuleDict()
        for band, cols in band_cols.items():
            if len(cols) == 0:
                continue
            self.heads[band] = nn.Sequential(
                nn.Linear(rep_dim * 4, hidden), nn.LayerNorm(hidden), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(hidden // 2, len(cols)))
            self.register_buffer(f"idx_{band}",
                                 torch.tensor(cols, dtype=torch.long), persistent=False)

    def drug_reps(self, feats: dict) -> torch.Tensor:
        parts = []
        if self.use_graph:
            g = self.graph_proj(feats["graph_emb"]) * feats["has_graph"]
            parts.append(torch.cat([g, feats["has_graph"]], dim=-1))
        if self.use_id:
            parts.append(self.id_emb(feats["id_idx"]))
        if self.use_name:
            parts.append(self.name_emb(feats["name_input"], feats["name_offsets"]))
        if self.use_cat:
            parts.append(self.cat_emb(feats["cat_idx"]))
        return self.fuse(torch.cat(parts, dim=-1))

    def pair_rep(self, feats, d1_idx, d2_idx):
        reps = self.drug_reps(feats)
        r1, r2 = reps[d1_idx], reps[d2_idx]
        return torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], dim=-1)

    def forward_bands(self, feats, d1_idx, d2_idx) -> dict:
        """Per-band logits dict (TRAIN): each head -> (B, |band|)."""
        pr = self.pair_rep(feats, d1_idx, d2_idx)
        return {band: head(pr) for band, head in self.heads.items()}

    def forward(self, feats, d1_idx, d2_idx) -> torch.Tensor:
        """Reassembled full (B, total_labels) logits (INFER)."""
        pr = self.pair_rep(feats, d1_idx, d2_idx)
        B = pr.shape[0]
        full = torch.full((B, self.total_labels), -1e4, device=pr.device)
        for band, head in self.heads.items():
            full[:, getattr(self, f"idx_{band}")] = head(pr)
        return full

    def warm_start_band(self, source: str, target: str) -> None:
        """Stage 3B hook: copy the SHARED trunk (all but final Linear) of the
        source head into the target head; leave the final classifier fresh so it
        is re-balanced, not inheriting head-class bias (Decoupling)."""
        if source not in self.heads or target not in self.heads:
            return
        s, t = list(self.heads[source]), list(self.heads[target])
        for sl, tl in zip(s[:-1], t[:-1]):
            if type(sl) is type(tl) and hasattr(sl, "state_dict"):
                try:
                    tl.load_state_dict(sl.state_dict())
                except Exception:
                    pass
        if isinstance(t[-1], nn.Linear):
            nn.init.zeros_(t[-1].bias)


class SemanticStratifiedModel(nn.Module):
    """Stage 3C: Stage-3B base + LABEL-SEMANTIC projection in the classifier.

    Same shared multi-modal representation + PARALLEL band heads + transfer-init
    hook as StratifiedMultiModalModel. Difference: each band's logit adds a
    semantic term so labels with similar name embeddings share classifier
    structure (a rare label borrows from lexically-similar labels):

        logit_band = base_linear(trunk(pair_rep))                  # learned per label
                   + (trunk(pair_rep) @ P) @ E_band.T              # semantic sharing

    P (trunk_dim x emb_dim) is learned and SHARED across bands; E_band is the
    FIXED label-name embedding for that band's labels. The final base classifier
    is still per-label, so heads stay decoupled (parallel, no cascade).
    """

    def __init__(self, n_drugs, n_tokens, n_categories, band_cols: dict,
                 total_labels: int, label_emb: dict,
                 graph_dim=128, id_dim=64, name_dim=64, cat_dim=16, rep_dim=128,
                 hidden=512, dropout=0.2, use_graph=True, use_id=True,
                 use_name=True, use_cat=True):
        super().__init__()
        self.use_graph, self.use_id, self.use_name, self.use_cat = \
            use_graph, use_id, use_name, use_cat
        if use_graph:
            self.graph_proj = nn.Linear(graph_dim, graph_dim)
        if use_id:
            self.id_emb = nn.Embedding(n_drugs, id_dim)
        if use_name:
            self.name_emb = nn.EmbeddingBag(n_tokens, name_dim, mode="mean")
        if use_cat:
            self.cat_emb = nn.Embedding(n_categories, cat_dim)
        in_dim = ((graph_dim + 1) if use_graph else 0) + (id_dim if use_id else 0) \
            + (name_dim if use_name else 0) + (cat_dim if use_cat else 0)
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, rep_dim), nn.LayerNorm(rep_dim), nn.ELU(), nn.Dropout(dropout))

        self.total_labels = total_labels
        self.trunk_dim = hidden // 2
        emb_dim = next(iter(label_emb.values())).shape[0]
        self.sem_proj = nn.Linear(self.trunk_dim, emb_dim, bias=False)  # shared P
        self.sem_scale = nn.Parameter(torch.tensor(0.1))               # learned mix weight

        self.trunks = nn.ModuleDict()
        self.finals = nn.ModuleDict()
        for band, cols in band_cols.items():
            if len(cols) == 0:
                continue
            self.trunks[band] = nn.Sequential(
                nn.Linear(rep_dim * 4, hidden), nn.LayerNorm(hidden), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(hidden, self.trunk_dim), nn.LayerNorm(self.trunk_dim), nn.ELU(), nn.Dropout(dropout))
            self.finals[band] = nn.Linear(self.trunk_dim, len(cols))
            self.register_buffer(f"idx_{band}", torch.tensor(cols, dtype=torch.long), persistent=False)
            E = np.stack([label_emb[c] for c in cols]).astype(np.float32)  # FIXED label emb
            self.register_buffer(f"E_{band}", torch.tensor(E), persistent=False)

    def drug_reps(self, feats):
        parts = []
        if self.use_graph:
            g = self.graph_proj(feats["graph_emb"]) * feats["has_graph"]
            parts.append(torch.cat([g, feats["has_graph"]], dim=-1))
        if self.use_id:
            parts.append(self.id_emb(feats["id_idx"]))
        if self.use_name:
            parts.append(self.name_emb(feats["name_input"], feats["name_offsets"]))
        if self.use_cat:
            parts.append(self.cat_emb(feats["cat_idx"]))
        return self.fuse(torch.cat(parts, dim=-1))

    def pair_rep(self, feats, d1, d2):
        reps = self.drug_reps(feats); r1, r2 = reps[d1], reps[d2]
        return torch.cat([r1, r2, (r1 - r2).abs(), r1 * r2], dim=-1)

    def _band_logit(self, band, pr):
        t = self.trunks[band](pr)
        base = self.finals[band](t)
        sem = (self.sem_proj(t)) @ getattr(self, f"E_{band}").t()  # (B, n_band)
        return base + self.sem_scale * sem

    def forward_bands(self, feats, d1, d2) -> dict:
        pr = self.pair_rep(feats, d1, d2)
        return {band: self._band_logit(band, pr) for band in self.trunks}

    def forward(self, feats, d1, d2):
        pr = self.pair_rep(feats, d1, d2); B = pr.shape[0]
        full = torch.full((B, self.total_labels), -1e4, device=pr.device)
        for band in self.trunks:
            full[:, getattr(self, f"idx_{band}")] = self._band_logit(band, pr)
        return full

    def warm_start_band(self, source: str, target: str) -> None:
        """Transfer the shared TRUNK (not the per-label final) common->target."""
        if source not in self.trunks or target not in self.trunks:
            return
        self.trunks[target].load_state_dict(self.trunks[source].state_dict())
        nn.init.zeros_(self.finals[target].bias)


class LayeredMultiModalModel(StratifiedMultiModalModel):
    """The 4-LAYER clinical/statistical framework (common / mid / rare / serious_rare).

    Mechanically identical to StratifiedMultiModalModel — one SHARED no-drop
    multi-modal pair representation feeding PARALLEL, independently-trained,
    independently-evaluated heads (decoupling, Kang 2020; NOT a cascade). The
    only difference is the head taxonomy: instead of pure frequency bands, the
    rare end is split into `rare` (rare ∧ not-serious) and `serious_rare`
    (rare ∧ clinically serious), so the clinically critical layer is modelled and
    scored on its own. `layer_cols` is layer-name -> global column indices, e.g.
    {"common":[...], "mid":[...], "rare":[...], "serious_rare":[...]}.

    Heads are reachable as model.heads["common"|"mid"|"rare"|"serious_rare"].
    Optional shared-prior transfer: `warm_start_from_common()` copies the trained
    common-head TRUNK into the rarer heads (final classifier left fresh+zero-bias,
    so common-label frequency bias cannot leak into rare predictions).
    """

    LAYER_ORDER = ("common", "mid", "rare", "serious_rare")

    def __init__(self, n_drugs, n_tokens, n_categories, layer_cols: dict, total_labels: int, **kw):
        super().__init__(n_drugs, n_tokens, n_categories, layer_cols, total_labels, **kw)
        self.layer_cols = {k: list(v) for k, v in layer_cols.items() if len(v) > 0}

    def warm_start_from_common(self, targets=("mid", "rare", "serious_rare")) -> dict:
        """Transfer the common-head trunk into rarer heads. Returns a leak-check:
        per target, whether its FINAL classifier stayed fresh (must be True)."""
        check = {}
        for t in targets:
            if t in self.heads and "common" in self.heads:
                pre = self.heads[t][-1].weight.detach().clone()
                self.warm_start_band("common", t)
                post = self.heads[t][-1].weight.detach().clone()
                check[t] = bool(torch.equal(pre, post))  # final NOT copied -> True
        return check


# late import to keep module import cheap
import numpy as np  # noqa: E402
from pathlib import Path  # noqa: E402
