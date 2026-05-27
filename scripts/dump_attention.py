#!/usr/bin/env python
"""Dump per-atom co-attention weights for visualization and attribution.

For a given list of drug pairs (default: the worked examples in
artifacts/sample_predictions/sample_predictions.json), this script runs
the trained co-attention head with a forward hook that captures the
bilinear score matrix S = X_a W X_b^T and the softmax-normalized
attention `alpha^{a->b}` and `alpha^{b->a}`.

For each pair we save:
    artifacts/attention/{drug_a}_x_{drug_b}/
        scores.npy              # raw S, shape (N_a, N_b)
        alpha_a_to_b.npy        # row-softmax of S
        alpha_b_to_a.npy        # row-softmax of S^T
        atoms_a.json            # atom symbol + index per node of drug A
        atoms_b.json
        heatmap.png             # alpha_a_to_b visualized
        top_pairs.json          # top-K atom-atom attention scores w/ labels

This is the experimental side of "substructure attribution" — concrete
artifacts that future work can use to compute pharmacophore overlap.

Usage:
    python scripts/dump_attention.py
    python scripts/dump_attention.py --pairs "Aspirin:CC(=O)Oc1ccccc1C(=O)O" \
        "Ibuprofen:CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.features.graphs import smiles_to_graph
from src.ddi_risk_explorer.inference.predictor import DDIPredictor
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.models.pair_classifier import CoAttentionPairHead

log = logging.getLogger("dump_attention")
ATTN_DIR = settings.metrics_dir.parent / "attention"

DEFAULT_PAIRS = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "Ibuprofen", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
     "Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Atorvastatin",
     "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O",
     "Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", nargs="+", default=None,
                   help="Pairs as 'name:SMILES name:SMILES name:SMILES name:SMILES' "
                        "(every 2 entries are one pair)")
    p.add_argument("--top-k", type=int, default=10,
                   help="Top-K atom-atom attention pairs to record per drug pair")
    return p.parse_args()


def _parse_pairs(raw: list[str] | None) -> list[tuple[str, str, str, str]]:
    if not raw:
        return DEFAULT_PAIRS
    if len(raw) % 2 != 0:
        raise ValueError("--pairs must have an even number of name:SMILES tokens")
    out = []
    for i in range(0, len(raw), 4):
        a = raw[i].split(":", 1); b = raw[i + 1].split(":", 1)
        c = raw[i + 2].split(":", 1); d = raw[i + 3].split(":", 1)
        out.append((a[0], a[1], c[0], c[1]))  # 4-token grouping
        break  # only one pair from this group
    # Simpler: every 2 tokens are one drug, every 4 tokens are one pair
    out = []
    for i in range(0, len(raw), 4):
        chunk = raw[i:i + 4]
        if len(chunk) != 4:
            break
        n_a, s_a = chunk[0].split(":", 1)
        n_b, s_b = chunk[2].split(":", 1)
        out.append((n_a, s_a, n_b, s_b))
    return out or DEFAULT_PAIRS


def _atoms_from_smiles(smiles: str) -> list[dict]:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return [
        {"idx": a.GetIdx(), "symbol": a.GetSymbol(), "aromatic": bool(a.GetIsAromatic())}
        for a in mol.GetAtoms()
    ]


@torch.no_grad()
def _co_attention_forward(head: CoAttentionPairHead, x_a, batch_a, x_b, batch_b):
    """Re-implement the forward to expose S, alpha tensors (single-pair only)."""
    dense_a, mask_a = to_dense_batch(x_a, batch_a)  # (1, N_a, D)
    dense_b, mask_b = to_dense_batch(x_b, batch_b)  # (1, N_b, D)
    scores = torch.einsum("bid,de,bje->bij", dense_a, head.W, dense_b)
    joint_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
    scores = scores.masked_fill(~joint_mask, float("-inf"))
    alpha_ab = torch.softmax(scores, dim=2)
    alpha_ba = torch.softmax(scores.transpose(1, 2), dim=2)
    alpha_ab = torch.nan_to_num(alpha_ab, nan=0.0)
    alpha_ba = torch.nan_to_num(alpha_ba, nan=0.0)
    return scores.squeeze(0).cpu().numpy(), alpha_ab.squeeze(0).cpu().numpy(), alpha_ba.squeeze(0).cpu().numpy()


def _safe_dir(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _heatmap(matrix: np.ndarray, atoms_a: list[dict], atoms_b: list[dict],
             title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(5, 0.32 * len(atoms_b) + 2),
                                    max(4, 0.32 * len(atoms_a) + 2)))
    im = ax.imshow(matrix, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(atoms_b)))
    ax.set_xticklabels([f"{a['symbol']}{a['idx']}" for a in atoms_b],
                       rotation=90, fontsize=7)
    ax.set_yticks(range(len(atoms_a)))
    ax.set_yticklabels([f"{a['symbol']}{a['idx']}" for a in atoms_a], fontsize=7)
    ax.set_xlabel("Drug B atoms")
    ax.set_ylabel("Drug A atoms")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_logging()
    args = parse_args()
    pairs = _parse_pairs(args.pairs)

    predictor = DDIPredictor.from_checkpoint()
    head = predictor.model.head
    if not isinstance(head, CoAttentionPairHead):
        raise RuntimeError(
            "Loaded checkpoint does not use CoAttentionPairHead — "
            "attention dump only applies to head='co_attention'."
        )
    encoder = predictor.model.encoder
    device = predictor.device
    encoder.eval(); head.eval()

    ATTN_DIR.mkdir(parents=True, exist_ok=True)
    for (name_a, sm_a, name_b, sm_b) in pairs:
        g1, g2 = smiles_to_graph(sm_a), smiles_to_graph(sm_b)
        if g1 is None or g2 is None:
            log.warning("Skip %s + %s: SMILES parse failed", name_a, name_b)
            continue
        batch_a = Batch.from_data_list([g1]).to(device)
        batch_b = Batch.from_data_list([g2]).to(device)
        with torch.no_grad():
            edge_attr_a = batch_a.edge_attr
            edge_attr_b = batch_b.edge_attr
            if not predictor.model.use_edge_features and edge_attr_a is not None:
                edge_attr_a = torch.zeros_like(edge_attr_a)
                edge_attr_b = torch.zeros_like(edge_attr_b)
            n_a = encoder(batch_a.x, batch_a.edge_index, edge_attr_a)
            n_b = encoder(batch_b.x, batch_b.edge_index, edge_attr_b)
        S, A_ab, A_ba = _co_attention_forward(head, n_a, batch_a.batch, n_b, batch_b.batch)

        atoms_a = _atoms_from_smiles(sm_a)
        atoms_b = _atoms_from_smiles(sm_b)

        pair_dir = ATTN_DIR / f"{_safe_dir(name_a)}_x_{_safe_dir(name_b)}"
        pair_dir.mkdir(parents=True, exist_ok=True)
        np.save(pair_dir / "scores.npy", S)
        np.save(pair_dir / "alpha_a_to_b.npy", A_ab)
        np.save(pair_dir / "alpha_b_to_a.npy", A_ba)
        (pair_dir / "atoms_a.json").write_text(json.dumps(atoms_a, indent=2))
        (pair_dir / "atoms_b.json").write_text(json.dumps(atoms_b, indent=2))

        flat = A_ab.flatten()
        idx = np.argsort(flat)[-args.top_k:][::-1]
        top_pairs = []
        for k in idx:
            i, j = divmod(int(k), A_ab.shape[1])
            top_pairs.append({
                "drug_a_atom": atoms_a[i] if i < len(atoms_a) else None,
                "drug_b_atom": atoms_b[j] if j < len(atoms_b) else None,
                "alpha_a_to_b": float(A_ab[i, j]),
                "score": float(S[i, j]),
            })
        (pair_dir / "top_pairs.json").write_text(json.dumps(top_pairs, indent=2))

        _heatmap(
            A_ab, atoms_a, atoms_b,
            f"alpha (A={name_a} to B={name_b})",
            pair_dir / "heatmap.png",
        )
        log.info("Dumped attention for %s + %s -> %s", name_a, name_b, pair_dir)

    print()
    print(f"Wrote attention artefacts for {len(pairs)} pair(s) under {ATTN_DIR}")


if __name__ == "__main__":
    main()
