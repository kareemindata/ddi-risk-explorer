#!/usr/bin/env python
"""Push the v1.1 model files + Gradio app to the kareem-khaled HF Space.

Updates two repos in place — does NOT delete or recreate either:

  Space:  kareem-khaled/ddi-risk-explorer
    app.py            — fresh two-tab Gradio app (L1 + L2 placeholder)
    model.py          — vendored minimal subset of the encoder + head classes
    requirements.txt  — runtime deps for the Space
    model.pt          — Layer 1 deployed checkpoint (warm, 96.39% top-1)
    label_map.json    — DrugBank 86-class label map
    README.md         — Space front-matter + two-layer description

  Model: kareem-khaled/ddi-risk-explorer-gnn
    model.pt              — Layer 1 deployed (warm)
    model_warm.pt         — preserved warm copy
    model_cold.pt         — cold-drug split
    results.json          — Layer 1 warm test metrics
    results_warm.json     — preserved warm copy
    results_cold.json     — Layer 1 cold test metrics
    twosides_sweep.json   — Layer 2 sweep verdict
    twosides_head_th{200,500,1000,2000}.pt   — Layer 2 per-threshold heads
    label_map.json        — DrugBank 86-class label map
    config.json           — model architecture config (unchanged)
    README.md             — model card

Run with the user already authenticated via `huggingface-cli login` —
this script does NOT take credentials directly.
"""

import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "kareem-khaled/ddi-risk-explorer"
MODEL_ID = "kareem-khaled/ddi-risk-explorer-gnn"

# ----------------------------------------------------------------------
# Vendored model code that ships in the Space (kept minimal — pulls only
# from pytorch + torch_geometric + rdkit, no internal package dependency).
# ----------------------------------------------------------------------
SPACE_MODEL_PY = '''"""Vendored DDI model — Edge-aware GINEConv encoder + bilinear co-attention.

Self-contained for the HuggingFace Space; mirrors the training-time
architecture in src/ddi_risk_explorer/models/. Kept in sync with the v1.1
checkpoint shipped alongside this file.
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
from torch_geometric.utils import to_dense_batch


# ---------- featurization (77-d atom, 14-d bond) ----------------------
NODE_FEATURE_DIM = 77
EDGE_FEATURE_DIM = 14

_ATOM_TYPES = [
    "C","N","O","S","F","Si","P","Cl","Br","Mg","Na","Ca","Fe","As","Al",
    "I","B","V","K","Tl","Yb","Sb","Sn","Ag","Pd","Co","Se","Ti","Zn","H",
    "Li","Ge","Cu","Au","Ni","Cd","In","Mn","Zr","Cr","Pt","Hg","Pb","other",
]
_DEGREES = list(range(7))
_NUM_HS = list(range(5))
_FORMAL_CHARGES = [-2, -1, 0, 1, 2]
_HYBRIDIZATIONS = ["SP","SP2","SP3","SP3D","SP3D2","other"]
_CHIRAL_TAGS = ["CHI_UNSPECIFIED","CHI_TETRAHEDRAL_CW","CHI_TETRAHEDRAL_CCW","other"]
_NUM_RADICAL_E = [0, 1, 2, "other"]
_BOND_TYPES = ["SINGLE","DOUBLE","TRIPLE","AROMATIC","other"]
_BOND_STEREO = ["STEREONONE","STEREOANY","STEREOZ","STEREOE","STEREOCIS","STEREOTRANS","other"]


def _one_hot(value, choices):
    vec = [0] * len(choices)
    idx = choices.index(value) if value in choices else len(choices) - 1
    vec[idx] = 1
    return vec


def _atom_features(atom):
    symbol = atom.GetSymbol() if atom.GetSymbol() in _ATOM_TYPES else "other"
    hyb = str(atom.GetHybridization()).split(".")[-1]
    chir = str(atom.GetChiralTag()).split(".")[-1]
    n_rad = atom.GetNumRadicalElectrons()
    n_rad_key = n_rad if n_rad in (0, 1, 2) else "other"
    return (
        _one_hot(symbol, _ATOM_TYPES)
        + _one_hot(atom.GetDegree(), _DEGREES)
        + _one_hot(atom.GetTotalNumHs(), _NUM_HS)
        + _one_hot(atom.GetFormalCharge(), _FORMAL_CHARGES)
        + _one_hot(hyb, _HYBRIDIZATIONS)
        + _one_hot(chir, _CHIRAL_TAGS)
        + _one_hot(n_rad_key, _NUM_RADICAL_E)
        + [int(atom.GetIsAromatic())]
        + [int(atom.IsInRing())]
    )


def _bond_features(bond):
    btype = str(bond.GetBondType()).split(".")[-1]
    stereo = str(bond.GetStereo()).split(".")[-1]
    return (
        _one_hot(btype, _BOND_TYPES)
        + [int(bond.GetIsConjugated())]
        + [int(bond.IsInRing())]
        + _one_hot(stereo, _BOND_STEREO)
    )


def smiles_to_graph(smiles: str):
    from rdkit import Chem, RDLogger
    from torch_geometric.data import Data
    RDLogger.DisableLog("rdApp.*")
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edge_src, edge_dst, edge_feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        edge_src += [i, j]
        edge_dst += [j, i]
        edge_feats += [bf, bf]
    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=x.size(0))


# ---------- encoder + heads -------------------------------------------
def _build_gine(in_dim, out_dim, edge_dim):
    mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ELU(), nn.Linear(out_dim, out_dim))
    return GINEConv(nn=mlp, edge_dim=edge_dim, train_eps=True)


class GNNEncoder(nn.Module):
    def __init__(self, node_features=NODE_FEATURE_DIM, edge_features=EDGE_FEATURE_DIM,
                 hidden_dim=256, embedding_dim=128, num_layers=4, dropout=0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ELU()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.convs.append(_build_gine(node_features, hidden_dim, edge_features))
        self.bns.append(BatchNorm(hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(_build_gine(hidden_dim, hidden_dim, edge_features))
            self.bns.append(BatchNorm(hidden_dim))
        self.convs.append(_build_gine(hidden_dim, embedding_dim, edge_features))
        self.bns.append(BatchNorm(embedding_dim))
        self.pool_proj = nn.Linear(embedding_dim * 3, embedding_dim)

    def forward(self, x, edge_index, edge_attr):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = self.act(x)
            x = self.dropout(x)
        return x

    def pool(self, node_emb, batch):
        h = torch.cat([
            global_mean_pool(node_emb, batch),
            global_max_pool(node_emb, batch),
            global_add_pool(node_emb, batch),
        ], dim=-1)
        return self.pool_proj(h)


class CoAttentionPairHead(nn.Module):
    def __init__(self, node_dim=128, hidden_dim=256, num_classes=86, dropout=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.empty(node_dim, node_dim))
        nn.init.xavier_uniform_(self.W)
        self.proj = nn.Linear(node_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    @staticmethod
    def _masked_mean(dense, mask):
        m = mask.float().unsqueeze(-1)
        s = (dense * m).sum(dim=1)
        n = m.sum(dim=1).clamp(min=1.0)
        return s / n

    def forward(self, x_a, batch_a, x_b, batch_b):
        dense_a, mask_a = to_dense_batch(x_a, batch_a)
        dense_b, mask_b = to_dense_batch(x_b, batch_b)
        scores = torch.einsum("bid,de,bje->bij", dense_a, self.W, dense_b)
        joint_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        scores = scores.masked_fill(~joint_mask, float("-inf"))
        attn_ab = torch.nan_to_num(torch.softmax(scores, dim=2), nan=0.0)
        attn_ba = torch.nan_to_num(torch.softmax(scores.transpose(1, 2), dim=2), nan=0.0)
        ctx_a = torch.bmm(attn_ab, dense_b)
        ctx_b = torch.bmm(attn_ba, dense_a)
        emb_a = self._masked_mean(dense_a, mask_a)
        emb_b = self._masked_mean(dense_b, mask_b)
        emb_a_ctx = self._masked_mean(ctx_a, mask_a)
        emb_b_ctx = self._masked_mean(ctx_b, mask_b)
        h = torch.cat([self.proj(emb_a), self.proj(emb_b), self.proj(emb_a_ctx), self.proj(emb_b_ctx)], dim=-1)
        return self.classifier(h)


class DDIModel(nn.Module):
    def __init__(self, num_classes=86, hidden_dim=256, embedding_dim=128, num_layers=4, dropout=0.2):
        super().__init__()
        self.encoder = GNNEncoder(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim, embedding_dim, num_layers, dropout)
        self.head = CoAttentionPairHead(node_dim=embedding_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
        self.head_kind = "co_attention"

    def forward(self, batch_a, batch_b):
        node_a = self.encoder(batch_a.x, batch_a.edge_index, batch_a.edge_attr)
        node_b = self.encoder(batch_b.x, batch_b.edge_index, batch_b.edge_attr)
        return self.head(node_a, batch_a.batch, node_b, batch_b.batch)
'''

SPACE_APP_PY = '''"""Drug Interaction Risk Explorer — HuggingFace Space (two-layer).

Layer 1 (DrugBank, 86 classes) — deployed and live.
Layer 2 (TwoSides, multi-label) — sweep did not promote a winner; the tab is
visible for reference but disabled until a head clears the >=95% AUROC /
>=70% labels gate. See artifacts/metrics/twosides_sweep.json on the GitHub
repo for the full sweep verdict.
"""

import json
from pathlib import Path

import gradio as gr
import torch
from torch_geometric.data import Batch

from model import DDIModel, smiles_to_graph

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(ROOT / "label_map.json") as f:
    LABEL_MAP = {int(k): v for k, v in json.load(f).items()}

ckpt = torch.load(ROOT / "model.pt", map_location=device, weights_only=False)
model = DDIModel().to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()


def get_label_text(label_id: int, drug1: str, drug2: str) -> str:
    template = LABEL_MAP.get(label_id, f"Unknown interaction type {label_id}.")
    return template.replace("#Drug1", drug1).replace("#Drug2", drug2)


@torch.no_grad()
def predict_layer1(smiles_a, smiles_b, name_a, name_b, top_k):
    if not smiles_a or not smiles_b:
        return "Both SMILES strings are required."
    g1 = smiles_to_graph(smiles_a)
    g2 = smiles_to_graph(smiles_b)
    if g1 is None:
        return f"Could not parse SMILES for drug A: {smiles_a[:60]}"
    if g2 is None:
        return f"Could not parse SMILES for drug B: {smiles_b[:60]}"

    ba = Batch.from_data_list([g1]).to(device)
    bb = Batch.from_data_list([g2]).to(device)
    logits = model(ba, bb)
    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
    top_k = max(1, min(int(top_k), 86))
    top_probs, top_idx = probs.topk(top_k)

    lines = [f"### {name_a or \'Drug A\'} × {name_b or \'Drug B\'}", ""]
    for rank, (p, idx) in enumerate(zip(top_probs.tolist(), top_idx.tolist()), start=1):
        label_id = idx + 1
        text = get_label_text(label_id, name_a or "Drug A", name_b or "Drug B")
        lines.append(f"**{rank}.** {text}  ·  **{p * 100:.1f}%**")
    lines.append("")
    lines.append("_Research and educational use only. Not for clinical or medical decisions._")
    return "\\n".join(lines)


with gr.Blocks(
    title="DDI Risk Explorer · Two-layer GNN",
    theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"),
) as demo:
    gr.Markdown(
        """# Drug Interaction Risk Explorer · Two-layer GNN

Predicts drug-drug interactions over a shared molecular encoder serving two complementary tasks:

- **Layer 1 — DrugBank** (86-class softmax) — *what kind of interaction?* Top-1 = 96.39 %, Top-3 = 99.69 %, Macro-F1 = 93.20 % on the warm split.
- **Layer 2 — TwoSides** (multi-label sigmoid) — *which side effects might co-occur?* Sweep over frequency thresholds (200 / 500 / 1000 / 2000); no head currently passes the deployment quality gate (≥95 % AUROC on ≥70 % of labels). See [GitHub repo](https://github.com/kareemindata/ddi-risk-explorer) for per-threshold AUROC plots.

[📄 Companion paper · IEEE Xplore 11428029](https://ieeexplore.ieee.org/abstract/document/11428029) · ⚠ research use only.
"""
    )

    with gr.Tabs():
        with gr.Tab("Layer 1 — Interaction type", id=0):
            with gr.Row():
                smiles_a1 = gr.Textbox(label="Drug A — SMILES", value="CC(=O)Oc1ccccc1C(=O)O", placeholder="SMILES")
                smiles_b1 = gr.Textbox(label="Drug B — SMILES", value="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", placeholder="SMILES")
            with gr.Row():
                name_a1 = gr.Textbox(label="Drug A — display name", value="Aspirin")
                name_b1 = gr.Textbox(label="Drug B — display name", value="Ibuprofen")
            top_k1 = gr.Slider(1, 10, value=3, step=1, label="Top-K predictions")
            run1 = gr.Button("Predict interaction type", variant="primary")
            out1 = gr.Markdown()
            run1.click(predict_layer1, inputs=[smiles_a1, smiles_b1, name_a1, name_b1, top_k1], outputs=out1)

            gr.Examples(
                examples=[
                    ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "Aspirin", "Ibuprofen", 3],
                    ["CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "CC(=O)Oc1ccccc1C(=O)O", "Warfarin", "Aspirin", 3],
                    ["CN(C)C(=N)NC(=N)N", "N[C@@H](CCCCN)C(=O)N1CCC[C@H]1C(=O)O", "Metformin", "Lisinopril", 3],
                ],
                inputs=[smiles_a1, smiles_b1, name_a1, name_b1, top_k1],
                fn=predict_layer1,
                outputs=out1,
                cache_examples=False,
            )

        with gr.Tab("Layer 2 — Side effects (in progress)", id=1):
            gr.Markdown(
                """### Layer 2 status

The TwoSides multi-label head was trained at four frequency thresholds (200 / 500 / 1000 / 2000), but **no threshold cleared the deployment quality gate** (≥95 % AUROC on ≥70 % of labels). Macro-AUROC across thresholds: 0.74–0.79.

Per-threshold heads are available in the GitHub repo at `artifacts/checkpoints/twosides_head_th*.pt` for downstream research use, but Layer 2 is **not deployed in this Space** until a head clears the gate.

**Path forward** — see `artifacts/metrics/twosides_sweep.json` for the full per-label AUROC distribution. Next-iteration options:

- Unfreeze the top encoder layer (partial fine-tune)
- Add SE-feature augmentation (drug class, target overlap)
- Drop to a hand-curated vocabulary of clinically-critical SEs

[Open issue or PR](https://github.com/kareemindata/ddi-risk-explorer) on the repo to follow / contribute.
"""
            )


if __name__ == "__main__":
    demo.queue().launch()
'''

SPACE_README = '''---
title: DDI Risk Explorer
emoji: 💊
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 4.36.1
app_file: app.py
pinned: false
license: mit
short_description: Two-layer GNN for drug-drug interaction prediction
---

# Drug Interaction Risk Explorer · Two-layer GNN

Predicts drug-drug interactions from molecular SMILES using a shared GINE encoder serving two complementary tasks:

- **Layer 1 — DrugBank** (86-class softmax): *what kind of interaction?* — top-1 96.39 %, top-3 99.69 %, macro-F1 93.20 % on the warm split.
- **Layer 2 — TwoSides** (multi-label sigmoid): *which side effects might co-occur?* — sweep verdict in the linked GitHub repo; Layer 2 is currently below the deployment quality gate so the tab is informational only.

📄 Paper · [IEEE Xplore document 11428029](https://ieeexplore.ieee.org/abstract/document/11428029)
⚙ Code · [github.com/kareemindata/ddi-risk-explorer](https://github.com/kareemindata/ddi-risk-explorer)
🧠 Weights · [kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)

⚠ Research and educational use only. Not for clinical or medical decisions.
'''

SPACE_REQUIREMENTS = '''gradio==4.36.1
torch==2.3.1
torch-geometric==2.5.3
rdkit==2024.3.5
'''

MODEL_README = '''---
license: mit
tags:
  - drug-drug-interaction
  - graph-neural-networks
  - molecular-graphs
  - gine
  - drugbank
  - twosides
  - cheminformatics
library_name: pytorch
---

# Drug Interaction Risk Explorer · GNN weights · v1.1

Trained checkpoints for the [DDI Risk Explorer](https://github.com/kareemindata/ddi-risk-explorer) two-layer system. Companion to [IEEE Xplore document 11428029](https://ieeexplore.ieee.org/abstract/document/11428029).

## Files

| File | Layer | Split | Test top-1 | Test top-3 | Macro-F1 |
|---|---|---|---|---|---|
| `model.pt` | 1 (DrugBank) | warm | **96.39 %** | **99.69 %** | **93.20 %** |
| `model_warm.pt` | 1 (DrugBank) | warm | 96.39 % | 99.69 % | 93.20 % |
| `model_cold.pt` | 1 (DrugBank) | cold-drug (inductive) | 64.14 % | 84.14 % | 46.69 % |
| `twosides_head_th200.pt` | 2 (TwoSides) | warm | macro-AUROC 0.786 (1134 SEs) | — | — |
| `twosides_head_th500.pt` | 2 (TwoSides) | warm | macro-AUROC 0.774 (963 SEs) | — | — |
| `twosides_head_th1000.pt` | 2 (TwoSides) | warm | macro-AUROC 0.759 (782 SEs) | — | — |
| `twosides_head_th2000.pt` | 2 (TwoSides) | warm | macro-AUROC 0.741 (594 SEs) | — | — |

`model.pt` is the deployed Layer 1 checkpoint (warm split). Layer 2 heads ship for transparency — none cleared the ≥95 % AUROC / ≥70 % labels deployment gate, so no head is auto-promoted to `twosides_head.pt`.

## Architecture

- Edge-aware **GINEConv** encoder, 4 layers, weight-tied between Drug A and Drug B
- 77-d atom features (atom type, degree, H, charge, hybridization, chirality, radical e⁻, aromaticity, ring) + 14-d bond features (type, conjugation, ring, stereo)
- Multi-pool readout: mean + max + sum → 256 → 128 hidden
- Layer 1 head: bilinear co-attention between per-atom embeddings (SSI-DDI-style)
- Layer 2 head: `[a; b; |a-b|; a*b]` MLP over pooled embeddings → multi-label sigmoid

## Loading

```python
import torch
from huggingface_hub import hf_hub_download

# Code: github.com/kareemindata/ddi-risk-explorer/src/ddi_risk_explorer/models/
from ddi_risk_explorer.models.ddi_model import DDIModel

ckpt_path = hf_hub_download("kareem-khaled/ddi-risk-explorer-gnn", "model.pt")
ckpt = torch.load(ckpt_path, weights_only=False)
model = DDIModel()
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

## Datasets

- **DrugBank DDI** via [PyTDC](https://tdcommons.ai/) — 191 808 drug pairs, 86 relation classes
- **TwoSides** (Tatonetti et al., *Sci. Transl. Med.* 2012) via PyTDC — 63 472 unique drug pairs aggregated to multi-hot vectors over 1 317 unique side effects

## Splits

- **warm** — PyTDC random split (134k / 19k / 38k); used by the published SOTA benchmark on this task
- **cold-drug** — 15 % drugs held out; every pair touching a held-out drug goes to test (109k / 27k / 55k). Honest novel-drug generalisation test

## Citation

If you use these weights, please cite the companion paper:

> M. Elsersy, K. Waly, A. Sherif. *Predicting Drug-Drug Interactions Using Graph Neural Networks: Towards Safer and Intelligent Prescriptions.* IEEE Xplore document 11428029.

⚠ **Research and educational use only.** These weights are not clinically validated and must not guide medical decisions.
'''


def upload_to_space(api: HfApi) -> None:
    """Upload Gradio app + vendored model code + Layer 1 checkpoint."""
    print(f"=== Uploading Space files to {SPACE_ID} ===")
    operations = [
        CommitOperationAdd(path_in_repo="app.py", path_or_fileobj=SPACE_APP_PY.encode()),
        CommitOperationAdd(path_in_repo="model.py", path_or_fileobj=SPACE_MODEL_PY.encode()),
        CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=SPACE_REQUIREMENTS.encode()),
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=SPACE_README.encode()),
        CommitOperationAdd(path_in_repo="model.pt", path_or_fileobj=str(ROOT / "artifacts" / "checkpoints" / "model.pt")),
    ]
    # Generate label_map.json from the source file
    label_map_path = ROOT / "src" / "ddi_risk_explorer" / "data" / "label_map.py"
    label_map_text = label_map_path.read_text()
    # extract LABEL_MAP dict via exec
    ns: dict = {}
    exec(label_map_text, ns)
    label_map_json = json.dumps({str(k): v for k, v in ns["LABEL_MAP"].items()}, indent=2)
    operations.append(CommitOperationAdd(path_in_repo="label_map.json", path_or_fileobj=label_map_json.encode()))

    api.create_commit(
        repo_id=SPACE_ID,
        repo_type="space",
        operations=operations,
        commit_message="v1.1: two-tab Gradio (L1 deployed, L2 informational) + new model.pt (96.39% top-1)",
    )
    print(f"  -> https://huggingface.co/spaces/{SPACE_ID}")


def upload_to_model_repo(api: HfApi) -> None:
    """Upload all v1.1 checkpoints + metrics + new README."""
    print(f"=== Uploading model files to {MODEL_ID} ===")
    ckpt_dir = ROOT / "artifacts" / "checkpoints"
    metrics_dir = ROOT / "artifacts" / "metrics"
    operations = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=MODEL_README.encode()),
    ]
    # Mandatory checkpoints
    for name in ["model.pt", "model_warm.pt", "model_cold.pt"]:
        p = ckpt_dir / name
        if p.exists():
            operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(p)))
        else:
            print(f"  WARN: missing {p}")
    # Layer 2 heads
    for p in sorted(ckpt_dir.glob("twosides_head_th*.pt")):
        operations.append(CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)))
    # Metrics JSONs
    for name in ["results.json", "results_warm.json", "results_cold.json", "twosides_sweep.json", "v1_summary.json"]:
        p = metrics_dir / name
        if p.exists():
            operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(p)))
        else:
            print(f"  WARN: missing {p}")
    # Per-threshold detail
    for p in sorted(metrics_dir.glob("twosides_th*.json")):
        operations.append(CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)))
    # Label map JSON
    label_map_path = ROOT / "src" / "ddi_risk_explorer" / "data" / "label_map.py"
    label_map_text = label_map_path.read_text()
    ns: dict = {}
    exec(label_map_text, ns)
    label_map_json = json.dumps({str(k): v for k, v in ns["LABEL_MAP"].items()}, indent=2)
    operations.append(CommitOperationAdd(path_in_repo="label_map.json", path_or_fileobj=label_map_json.encode()))

    api.create_commit(
        repo_id=MODEL_ID,
        repo_type="model",
        operations=operations,
        commit_message="v1.1: warm 96.39 + cold 64.14 Layer 1, 4x TwoSides Layer 2 heads, full sweep + per-threshold metrics",
    )
    print(f"  -> https://huggingface.co/{MODEL_ID}")


def main() -> None:
    api = HfApi()
    me = api.whoami()
    print(f"logged in as: {me.get('name')}")
    upload_to_model_repo(api)
    upload_to_space(api)
    print("\nBoth HF repos updated in place.")


if __name__ == "__main__":
    main()
