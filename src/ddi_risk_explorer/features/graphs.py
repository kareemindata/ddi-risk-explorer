"""Convert SMILES strings to PyTorch Geometric molecular graphs.

Atom features (60-dim total):
  - Atom type one-hot (44 types + 'other') = 45
  - Degree one-hot (0–6)                   =  7
  - Implicit H count one-hot (0–4)         =  5
  - Formal charge one-hot (-2,-1,0,1,2)    =  5
  - Is aromatic (binary)                   =  1
  Total                                    = 63  (padded to NODE_FEATURE_DIM)

Bond features are not used as edge attributes in this v1 (topology only).
"""

import logging
from typing import Optional

import torch
from torch_geometric.data import Data

log = logging.getLogger(__name__)

_ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca",
    "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag",
    "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni",
    "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "other",
]
_DEGREES = list(range(7))          # 0–6
_NUM_HS = list(range(5))           # 0–4
_FORMAL_CHARGES = [-2, -1, 0, 1, 2]

NODE_FEATURE_DIM: int = len(_ATOM_TYPES) + len(_DEGREES) + len(_NUM_HS) + len(_FORMAL_CHARGES) + 1


def _one_hot(value, choices: list) -> list[int]:
    vec = [0] * len(choices)
    idx = choices.index(value) if value in choices else len(choices) - 1
    vec[idx] = 1
    return vec


def _atom_features(atom) -> list[int]:
    symbol = atom.GetSymbol() if atom.GetSymbol() in _ATOM_TYPES else "other"
    return (
        _one_hot(symbol, _ATOM_TYPES)
        + _one_hot(atom.GetDegree(), _DEGREES)
        + _one_hot(atom.GetTotalNumHs(), _NUM_HS)
        + _one_hot(atom.GetFormalCharge(), _FORMAL_CHARGES)
        + [int(atom.GetIsAromatic())]
    )


def smiles_to_graph(smiles: str) -> Optional[Data]:
    """Convert a SMILES string to a PyG Data object.

    Returns None if RDKit cannot parse the SMILES (invalid molecules are
    filtered in the dataset collate function).
    """
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError as e:
        raise ImportError("RDKit is required. Install with: pip install rdkit") from e

    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        log.debug("RDKit failed to parse SMILES: %s", smiles[:60])
        return None

    # Node feature matrix
    x = torch.tensor(
        [_atom_features(atom) for atom in mol.GetAtoms()],
        dtype=torch.float,
    )

    # Edge index (undirected: add both directions for each bond)
    edge_src, edge_dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_src += [i, j]
        edge_dst += [j, i]

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    else:
        # Single-atom molecule: no bonds
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, num_nodes=x.size(0))
