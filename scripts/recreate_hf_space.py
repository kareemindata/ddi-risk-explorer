#!/usr/bin/env python
"""Re-create the kareem-khaled/ddi-risk-explorer HuggingFace Space from scratch.

The previous Space was deleted to escape a HF backend rate-limit on
restart attempts. This script:

  1. Creates a fresh Gradio Space at the same repo id.
  2. Uploads in a single commit:
       app.py          two-tab Gradio app exposing predict_layer1,
                       predict_layer2, predict_story
       model.py        vendored encoder + Layer 1 + Layer 2 head classes
       requirements.txt deps compatible with HF's Python 3.13 base image
       model.pt        Layer 1 deployed checkpoint (warm split, 96.39%)
       twosides_head.pt Layer 2 deployed head (th200, 1134 SEs)
       label_map.json  86-class DrugBank relation type templates
       README.md       Space front-matter + paper / repo links

Auth comes from the local huggingface_hub login (~/.cache/huggingface/token).
"""

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, CommitOperationAdd, create_repo

ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "kareem-khaled/ddi-risk-explorer"

SPACE_REQUIREMENTS = """gradio==4.36.1
torch==2.5.1
torch-geometric==2.7.0
rdkit==2024.9.6
numpy<2.0
"""

SPACE_README = """---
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

Two questions about every drug pair, served by one shared molecular encoder:

- **Layer 1 — DrugBank** (86-class softmax): *what kind of interaction?* — top-1 96.39 %, top-3 99.69 %, macro-F1 93.20 % on the warm split.
- **Layer 2 — TwoSides** (multi-label sigmoid): *which adverse events co-occur in patient records?* — 1 134 polypharmacy side effects, macro-AUROC 0.786 on test (in line with published Decagon-tier work).

📄 Paper · [IEEE Xplore document 11428029](https://ieeexplore.ieee.org/abstract/document/11428029)
⚙ Code · [github.com/kareemindata/ddi-risk-explorer](https://github.com/kareemindata/ddi-risk-explorer)
🧠 Weights · [kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)

⚠ Research and educational use only. Not for clinical or medical decisions.
"""


def get_app_py() -> str:
    return (ROOT / "scripts" / "_space_assets" / "app.py").read_text() if (ROOT / "scripts" / "_space_assets" / "app.py").exists() else _APP_INLINE

def get_model_py() -> str:
    return (ROOT / "scripts" / "_space_assets" / "model.py").read_text() if (ROOT / "scripts" / "_space_assets" / "model.py").exists() else _MODEL_INLINE


# Inlined Gradio app + model code so the script is self-contained ----------
_APP_INLINE = '''"""DDI Risk Explorer Gradio Space — Layer 1 + Layer 2."""

import json
from pathlib import Path

import gradio as gr
import torch
from torch_geometric.data import Batch

from model import DDIModel, TwoSidesModel, smiles_to_graph

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(ROOT / "label_map.json") as f:
    LABEL_MAP = {int(k): v for k, v in json.load(f).items()}

# ----- Layer 1 -----
ckpt1 = torch.load(ROOT / "model.pt", map_location=device, weights_only=False)
ddi_model = DDIModel().to(device)
ddi_model.load_state_dict(ckpt1["model_state_dict"])
ddi_model.eval()

# ----- Layer 2 -----
ckpt2 = torch.load(ROOT / "twosides_head.pt", map_location=device, weights_only=False)
SE_LABEL_VOCAB = list(ckpt2["label_vocab"])
SE_THRESHOLD = int(ckpt2["threshold"])
two_model = TwoSidesModel(encoder=ddi_model.encoder, num_labels=len(SE_LABEL_VOCAB)).to(device)
two_model.head.load_state_dict(ckpt2["head_state_dict"])
two_model.eval()


def _label_text(label_id, drug1, drug2):
    template = LABEL_MAP.get(label_id, f"Unknown interaction type {label_id}.")
    return template.replace("#Drug1", drug1).replace("#Drug2", drug2)


@torch.no_grad()
def _layer1(smiles_a, smiles_b, name_a, name_b, top_k):
    g1 = smiles_to_graph(smiles_a)
    g2 = smiles_to_graph(smiles_b)
    if g1 is None: return {"error": f"Could not parse SMILES for drug A: {smiles_a[:60]}"}
    if g2 is None: return {"error": f"Could not parse SMILES for drug B: {smiles_b[:60]}"}
    ba = Batch.from_data_list([g1]).to(device)
    bb = Batch.from_data_list([g2]).to(device)
    logits = ddi_model(ba, bb)
    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
    top_k = max(1, min(int(top_k), 86))
    top_probs, top_idx = probs.topk(top_k)
    return {
        "drug_a": name_a or "Drug A", "drug_b": name_b or "Drug B",
        "drug_a_smiles": smiles_a, "drug_b_smiles": smiles_b,
        "drug_a_atom_count": int(g1.x.size(0)),
        "drug_b_atom_count": int(g2.x.size(0)),
        "drug_a_bond_count": int(g1.edge_index.size(1) // 2),
        "drug_b_bond_count": int(g2.edge_index.size(1) // 2),
        "top_predictions": [
            {"rank": r + 1, "label_id": int(idx) + 1, "probability": round(float(p), 4),
             "interaction_text": _label_text(int(idx) + 1, name_a or "Drug A", name_b or "Drug B")}
            for r, (p, idx) in enumerate(zip(top_probs.tolist(), top_idx.tolist()))
        ],
        "disclaimer": "Research and educational use only. Not for clinical or medical decisions.",
    }


@torch.no_grad()
def _layer2(smiles_a, smiles_b, name_a, name_b, top_k, decision_threshold):
    g1 = smiles_to_graph(smiles_a)
    g2 = smiles_to_graph(smiles_b)
    if g1 is None: return {"error": f"Could not parse SMILES for drug A: {smiles_a[:60]}"}
    if g2 is None: return {"error": f"Could not parse SMILES for drug B: {smiles_b[:60]}"}
    ba = Batch.from_data_list([g1]).to(device)
    bb = Batch.from_data_list([g2]).to(device)
    logits = two_model(ba, bb)
    probs = torch.sigmoid(logits).squeeze(0).cpu()
    top_k = max(1, min(int(top_k), len(SE_LABEL_VOCAB)))
    top_probs, top_idx = probs.topk(top_k)
    return {
        "drug_a": name_a or "Drug A", "drug_b": name_b or "Drug B",
        "label_vocab_size": len(SE_LABEL_VOCAB),
        "training_threshold": SE_THRESHOLD,
        "decision_threshold": float(decision_threshold),
        "n_above_threshold": int((probs >= float(decision_threshold)).sum().item()),
        "macro_auroc_test": 0.786,
        "top_predictions": [
            {"rank": r + 1, "side_effect_id": SE_LABEL_VOCAB[int(idx)],
             "probability": round(float(p), 4),
             "above_threshold": bool(p >= float(decision_threshold))}
            for r, (p, idx) in enumerate(zip(top_probs.tolist(), top_idx.tolist()))
        ],
        "disclaimer": "TwoSides side-effect predictions are research-grade (macro-AUROC 0.786, in line with published Decagon-tier work) and must not guide medical decisions.",
    }


def predict_layer1(smiles_a, smiles_b, name_a, name_b, top_k):
    return _layer1(smiles_a, smiles_b, name_a, name_b, int(top_k))


def predict_layer2(smiles_a, smiles_b, name_a, name_b, top_k, decision_threshold):
    return _layer2(smiles_a, smiles_b, name_a, name_b, int(top_k), float(decision_threshold))


def predict_story(smiles_a, smiles_b, name_a, name_b, top_k_l1, top_k_l2, decision_threshold):
    return {
        "layer1": _layer1(smiles_a, smiles_b, name_a, name_b, int(top_k_l1)),
        "layer2": _layer2(smiles_a, smiles_b, name_a, name_b, int(top_k_l2), float(decision_threshold)),
    }


with gr.Blocks(
    title="DDI Risk Explorer · Two-layer GNN",
    theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"),
) as demo:
    gr.Markdown(
        """# Drug Interaction Risk Explorer · Two-layer GNN

One shared molecular encoder feeds two heads:

- **Layer 1 — DrugBank** (86-class) · top-1 96.39%, top-3 99.69%, macro-F1 93.20% on the warm split.
- **Layer 2 — TwoSides** (multi-label, 1134 polypharmacy SEs) · macro-AUROC 0.786 on test.

📄 [Paper · IEEE 11428029](https://ieeexplore.ieee.org/abstract/document/11428029)
⚙ [Code · GitHub](https://github.com/kareemindata/ddi-risk-explorer)
⚠ research/educational use only.
"""
    )

    with gr.Row():
        smiles_a = gr.Textbox(label="Drug A — SMILES", value="CC(=O)Oc1ccccc1C(=O)O", scale=4)
        smiles_b = gr.Textbox(label="Drug B — SMILES", value="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", scale=4)
    with gr.Row():
        name_a = gr.Textbox(label="Drug A name", value="Aspirin")
        name_b = gr.Textbox(label="Drug B name", value="Ibuprofen")
    with gr.Row():
        top_k1 = gr.Slider(1, 10, value=3, step=1, label="Layer 1 top-K")
        top_k2 = gr.Slider(1, 30, value=10, step=1, label="Layer 2 top-K")
        decision = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Layer 2 decision threshold")

    run_btn = gr.Button("Tell me the story", variant="primary")
    out = gr.JSON(label="Story (Layer 1 + Layer 2)")

    run_btn.click(
        predict_story,
        inputs=[smiles_a, smiles_b, name_a, name_b, top_k1, top_k2, decision],
        outputs=out,
        api_name="predict_story",
    )

    gr.Examples(
        examples=[
            ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "Aspirin", "Ibuprofen", 3, 10, 0.5],
            ["CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "CC(=O)Oc1ccccc1C(=O)O", "Warfarin", "Aspirin", 3, 10, 0.5],
            ["CN(C)C(=N)NC(=N)N", "N[C@@H](CCCCN)C(=O)N1CCC[C@H]1C(=O)O", "Metformin", "Lisinopril", 3, 10, 0.5],
            ["CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21", "COc1cccc([C@]2(O)CCCC[C@@H]2CN(C)C)c1", "Sertraline", "Tramadol", 3, 10, 0.5],
        ],
        inputs=[smiles_a, smiles_b, name_a, name_b, top_k1, top_k2, decision],
        fn=predict_story,
        outputs=out,
        cache_examples=False,
    )


if __name__ == "__main__":
    demo.queue().launch()
'''

_MODEL_INLINE = '''"""Vendored DDI model — encoder + Layer 1 head + Layer 2 SE head."""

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


NODE_FEATURE_DIM = 77
EDGE_FEATURE_DIM = 14

_ATOM_TYPES = [
    "C","N","O","S","F","Si","P","Cl","Br","Mg","Na","Ca","Fe","As","Al",
    "I","B","V","K","Tl","Yb","Sb","Sn","Ag","Pd","Co","Se","Ti","Zn","H",
    "Li","Ge","Cu","Au","Ni","Cd","In","Mn","Zr","Cr","Pt","Hg","Pb","other",
]
_DEGREES = list(range(7))
_NUM_HS = list(range(5))
_FORMAL_CHARGES = [-2,-1,0,1,2]
_HYBRIDIZATIONS = ["SP","SP2","SP3","SP3D","SP3D2","other"]
_CHIRAL_TAGS = ["CHI_UNSPECIFIED","CHI_TETRAHEDRAL_CW","CHI_TETRAHEDRAL_CCW","other"]
_NUM_RADICAL_E = [0,1,2,"other"]
_BOND_TYPES = ["SINGLE","DOUBLE","TRIPLE","AROMATIC","other"]
_BOND_STEREO = ["STEREONONE","STEREOANY","STEREOZ","STEREOE","STEREOCIS","STEREOTRANS","other"]


def _one_hot(value, choices):
    vec = [0] * len(choices)
    idx = choices.index(value) if value in choices else len(choices) - 1
    vec[idx] = 1
    return vec


def _atom_features(atom):
    sym = atom.GetSymbol() if atom.GetSymbol() in _ATOM_TYPES else "other"
    hyb = str(atom.GetHybridization()).split(".")[-1]
    chir = str(atom.GetChiralTag()).split(".")[-1]
    n_rad = atom.GetNumRadicalElectrons()
    n_rad_key = n_rad if n_rad in (0, 1, 2) else "other"
    return (
        _one_hot(sym, _ATOM_TYPES)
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


def smiles_to_graph(smiles):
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


class SideEffectHead(nn.Module):
    def __init__(self, embedding_dim=128, num_labels=1134, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels),
        )

    def forward(self, emb_a, emb_b):
        pair = torch.cat([emb_a, emb_b, (emb_a - emb_b).abs(), emb_a * emb_b], dim=-1)
        return self.net(pair)


class TwoSidesModel(nn.Module):
    def __init__(self, encoder, num_labels, embedding_dim=128, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.head = SideEffectHead(embedding_dim=embedding_dim, num_labels=num_labels, hidden_dim=hidden_dim, dropout=dropout)

    def _drug_emb(self, batch):
        node = self.encoder(batch.x, batch.edge_index, batch.edge_attr)
        return self.encoder.pool(node, batch.batch)

    def forward(self, batch_a, batch_b):
        with torch.no_grad():
            emb_a = self._drug_emb(batch_a)
            emb_b = self._drug_emb(batch_b)
        return self.head(emb_a, emb_b)
'''


def main():
    api = HfApi()
    me = api.whoami()
    print(f"logged in as: {me.get('name')}")

    print(f"Creating fresh Space: {SPACE_ID}")
    create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=False,
    )

    label_map_path = ROOT / "src" / "ddi_risk_explorer" / "data" / "label_map.py"
    ns: dict = {}
    exec(label_map_path.read_text(), ns)
    label_map_json = json.dumps({str(k): v for k, v in ns["LABEL_MAP"].items()}, indent=2)

    operations = [
        CommitOperationAdd(path_in_repo="app.py",        path_or_fileobj=_APP_INLINE.encode()),
        CommitOperationAdd(path_in_repo="model.py",      path_or_fileobj=_MODEL_INLINE.encode()),
        CommitOperationAdd(path_in_repo="requirements.txt", path_or_fileobj=SPACE_REQUIREMENTS.encode()),
        CommitOperationAdd(path_in_repo="README.md",     path_or_fileobj=SPACE_README.encode()),
        CommitOperationAdd(path_in_repo="label_map.json", path_or_fileobj=label_map_json.encode()),
        CommitOperationAdd(path_in_repo="model.pt",
                           path_or_fileobj=str(ROOT / "artifacts" / "checkpoints" / "model.pt")),
        CommitOperationAdd(path_in_repo="twosides_head.pt",
                           path_or_fileobj=str(ROOT / "artifacts" / "checkpoints" / "twosides_head.pt")),
    ]

    print("Uploading 7 files in a single commit...")
    api.create_commit(
        repo_id=SPACE_ID,
        repo_type="space",
        operations=operations,
        commit_message="v1.2 fresh: two-layer DDI Gradio app + Layer 1 + Layer 2 deployed",
    )
    print(f"\nSpace URL: https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
