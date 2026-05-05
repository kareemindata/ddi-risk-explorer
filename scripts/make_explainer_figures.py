"""Generate the GNN explainer figures embedded in README.md.

Outputs two PNGs to artifacts/figures/:
  - molecular_graph.png      : Aspirin atoms as nodes, bonds as edges.
                               Visualizes "what the GNN sees" before message passing.
  - drug_interaction_network.png : 6 well-known drugs as nodes, predicted top-1
                               DDI types as labeled edges. Demonstrates the model
                               working on a realistic mini-formulary.

Run with the trained checkpoint loaded:
    python scripts/make_explainer_figures.py
"""

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.inference.predictor import DDIPredictor

FIG_DIR = ROOT / "artifacts" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ACCENT = "#7c5cff"
ACCENT_2 = "#ff4d8d"
NEUTRAL = "#94a3b8"
GOOD = "#22c55e"
WARN = "#f59e0b"
BAD = "#ef4444"
TEXT = "#1f2937"
LIGHT = "#f1f5f9"

ATOM_COLOR = {
    "C": "#475569",
    "N": "#3b82f6",
    "O": "#ef4444",
    "F": "#10b981",
    "S": "#eab308",
    "P": "#f97316",
    "Cl": "#22c55e",
    "Br": "#a855f7",
    "I": "#9333ea",
    "H": "#cbd5e1",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 160,
})


def fig_molecular_graph(smiles: str = "CC(=O)Oc1ccccc1C(=O)O", name: str = "Aspirin") -> None:
    """Render a molecule as a coloured node-and-edge graph (the input view of the GNN)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()

    pos = {a.GetIdx(): (conf.GetAtomPosition(a.GetIdx()).x,
                        conf.GetAtomPosition(a.GetIdx()).y) for a in mol.GetAtoms()}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})

    ax = axes[0]
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        x = [pos[i][0], pos[j][0]]
        y = [pos[i][1], pos[j][1]]
        bt = bond.GetBondTypeAsDouble()
        is_aromatic = bond.GetIsAromatic()
        if is_aromatic:
            ax.plot(x, y, color=ACCENT_2, linewidth=2.2, alpha=0.9, zorder=1)
        elif bt == 2.0:
            dx, dy = x[1] - x[0], y[1] - y[0]
            length = (dx * dx + dy * dy) ** 0.5
            ox, oy = -dy / length * 0.07, dx / length * 0.07
            ax.plot([x[0] + ox, x[1] + ox], [y[0] + oy, y[1] + oy],
                    color="#374151", linewidth=1.6, zorder=1)
            ax.plot([x[0] - ox, x[1] - ox], [y[0] - oy, y[1] - oy],
                    color="#374151", linewidth=1.6, zorder=1)
        else:
            ax.plot(x, y, color="#374151", linewidth=2.0, zorder=1)

    for atom in mol.GetAtoms():
        x, y = pos[atom.GetIdx()]
        sym = atom.GetSymbol()
        color = ATOM_COLOR.get(sym, NEUTRAL)
        ax.scatter(x, y, s=620, c=color, edgecolors="white", linewidths=2.4, zorder=2)
        ax.text(x, y, sym, ha="center", va="center", fontsize=10, fontweight="bold",
                color="white", zorder=3)
        ax.text(x, y - 0.42, str(atom.GetIdx()), ha="center", va="center",
                fontsize=7, color=TEXT, alpha=0.75, zorder=3)

    ax.set_aspect("equal")
    ax.set_title(f"{name} as a molecular graph — {mol.GetNumAtoms()} atom nodes, {mol.GetNumBonds()} bond edges", pad=10)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    legend_atoms = sorted({a.GetSymbol() for a in mol.GetAtoms()})
    handles = [mpatches.Patch(color=ATOM_COLOR.get(s, NEUTRAL), label=s) for s in legend_atoms]
    handles.append(mpatches.Patch(color=ACCENT_2, label="aromatic bond"))
    handles.append(mpatches.Patch(color="#374151", label="single / double"))
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=2)

    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("How the GNN reads each atom", pad=10)

    ax.text(0.4, 9.0, "Each node carries a 77-dim feature vector:", fontsize=11,
            fontweight="bold", color=TEXT)

    feature_lines = [
        ("Atom type", "44 dims (one-hot: C, N, O, S, F, ...)"),
        ("Degree", "7 dims (number of neighbours)"),
        ("Implicit H count", "5 dims"),
        ("Formal charge", "5 dims (-2 ... +2)"),
        ("Hybridization", "6 dims (sp / sp2 / sp3 / ...)"),
        ("Chirality", "4 dims"),
        ("# radical electrons", "4 dims"),
        ("Is aromatic", "1 dim"),
        ("Is in ring", "1 dim"),
    ]
    for i, (k, v) in enumerate(feature_lines):
        y = 8.2 - i * 0.55
        ax.text(0.4, y, "•", fontsize=14, color=ACCENT, fontweight="bold")
        ax.text(0.85, y, k, fontsize=10, fontweight="bold", color=TEXT)
        ax.text(3.7, y, v, fontsize=9.5, color="#475569")

    ax.text(0.4, 3.2, "Each edge carries a 14-dim bond vector:", fontsize=11,
            fontweight="bold", color=TEXT)
    bond_lines = [
        ("Bond type", "5 dims (single/double/triple/aromatic/other)"),
        ("Is conjugated", "1 dim"),
        ("Is in ring", "1 dim"),
        ("Stereo", "7 dims (E/Z/cis/trans/...)"),
    ]
    for i, (k, v) in enumerate(bond_lines):
        y = 2.4 - i * 0.55
        ax.text(0.4, y, "•", fontsize=14, color=ACCENT_2, fontweight="bold")
        ax.text(0.85, y, k, fontsize=10, fontweight="bold", color=TEXT)
        ax.text(3.5, y, v, fontsize=9.5, color="#475569")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "molecular_graph.png")
    plt.close(fig)


SIX_DRUGS = [
    {"name": "Aspirin",      "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"name": "Ibuprofen",    "smiles": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"},
    {"name": "Warfarin",     "smiles": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"},
    {"name": "Metformin",    "smiles": "CN(C)C(=N)NC(=N)N"},
    {"name": "Atorvastatin", "smiles": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"},
    {"name": "Lisinopril",   "smiles": "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O"},
]


def _short(text: str, max_len: int = 38) -> str:
    text = text.replace("activities of", "↑").replace("activity of", "↑")
    if len(text) <= max_len:
        return text
    return text[:max_len - 1] + "…"


def fig_drug_interaction_network() -> None:
    """6 drugs as nodes, predicted top-1 interaction labels as edges."""
    predictor = DDIPredictor.from_checkpoint(device=torch.device("cpu"))

    G = nx.Graph()
    for d in SIX_DRUGS:
        G.add_node(d["name"])

    edge_data = []
    for i, da in enumerate(SIX_DRUGS):
        for db in SIX_DRUGS[i + 1:]:
            r = predictor.predict(da["smiles"], db["smiles"], da["name"], db["name"], top_k=1)
            top = r["top_predictions"][0]
            G.add_edge(da["name"], db["name"], prob=top["probability"], text=top["interaction_text"])
            edge_data.append((da["name"], db["name"], top["probability"], top["interaction_text"]))

    fig, (ax_net, ax_tab) = plt.subplots(
        1, 2, figsize=(15, 7.4), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    pos = nx.circular_layout(G, scale=1.0)

    edge_widths = [0.6 + 4.5 * G[u][v]["prob"] for u, v in G.edges()]
    edge_colors = []
    for u, v in G.edges():
        p = G[u][v]["prob"]
        if p >= 0.6: edge_colors.append(BAD)
        elif p >= 0.3: edge_colors.append(WARN)
        else: edge_colors.append(NEUTRAL)

    nx.draw_networkx_edges(G, pos, ax=ax_net, width=edge_widths, edge_color=edge_colors,
                           alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax_net, node_color=ACCENT, node_size=2600,
                           edgecolors="white", linewidths=2.5)
    label_pos = {n: (x * 1.22, y * 1.22) for n, (x, y) in pos.items()}
    nx.draw_networkx_labels(G, label_pos, ax=ax_net, font_size=12,
                            font_weight="bold", font_color=TEXT)

    for u, v in G.edges():
        x = (pos[u][0] + pos[v][0]) / 2
        y = (pos[u][1] + pos[v][1]) / 2
        p = G[u][v]["prob"]
        ax_net.text(x, y, f"{p*100:.0f}%", fontsize=8.5, ha="center", va="center",
                color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=TEXT, edgecolor="none", alpha=0.85))

    ax_net.set_xlim(-1.65, 1.65); ax_net.set_ylim(-1.55, 1.55)
    ax_net.set_aspect("equal")
    ax_net.set_title("6 common drugs · 15 predicted top-1 interactions",
                     fontsize=13, pad=12)
    ax_net.set_xticks([]); ax_net.set_yticks([])
    for spine in ax_net.spines.values():
        spine.set_visible(False)

    legend = [
        mpatches.Patch(color=BAD, label="confident (≥ 60 %)"),
        mpatches.Patch(color=WARN, label="moderate (30 – 60 %)"),
        mpatches.Patch(color=NEUTRAL, label="uncertain (< 30 %)"),
    ]
    ax_net.legend(handles=legend, loc="lower center", fontsize=9, frameon=False,
                  title="Top-1 confidence", title_fontsize=9, ncol=3,
                  bbox_to_anchor=(0.5, -0.05))

    edge_data.sort(key=lambda r: -r[2])
    ax_tab.set_xlim(0, 1); ax_tab.set_ylim(0, 1)
    ax_tab.set_xticks([]); ax_tab.set_yticks([])
    for spine in ax_tab.spines.values():
        spine.set_visible(False)
    ax_tab.set_title("Top-1 predictions, sorted by confidence", fontsize=13, pad=12, loc="left")

    n = len(edge_data)
    row_h = 0.93 / (n + 1)
    y0 = 0.97
    ax_tab.text(0.02, y0, "prob", fontsize=10, fontweight="bold", color=TEXT)
    ax_tab.text(0.13, y0, "drug pair", fontsize=10, fontweight="bold", color=TEXT)
    ax_tab.text(0.49, y0, "predicted interaction", fontsize=10, fontweight="bold", color=TEXT)
    ax_tab.plot([0.01, 0.99], [y0 - row_h * 0.4, y0 - row_h * 0.4],
                color="#cbd5e1", linewidth=0.8)

    for idx, (u, v, p, t) in enumerate(edge_data):
        y = y0 - row_h * (idx + 1)
        if p >= 0.6: dot_color = BAD
        elif p >= 0.3: dot_color = WARN
        else: dot_color = NEUTRAL
        ax_tab.scatter(0.025, y + row_h * 0.05, s=70, color=dot_color, zorder=2)
        ax_tab.text(0.06, y + row_h * 0.05, f"{p*100:.1f}%",
                    fontsize=9, color=TEXT, fontweight="bold", va="center")
        ax_tab.text(0.13, y + row_h * 0.05, f"{u} + {v}",
                    fontsize=9, color=TEXT, va="center")
        ax_tab.text(0.49, y + row_h * 0.05, _short(t, 56),
                    fontsize=8.5, color="#475569", va="center")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "drug_interaction_network.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_molecular_graph()
    print(f"Wrote molecular_graph.png to {FIG_DIR}")
    fig_drug_interaction_network()
    print(f"Wrote drug_interaction_network.png to {FIG_DIR}")


if __name__ == "__main__":
    main()
