"""Convert SMILES strings to PyTorch Geometric molecular graphs (v2).

v2 changes vs v1:
  * Atom features expanded: hybridization, chirality, in-ring, num-radical-e
    are now included (NODE_FEATURE_DIM 62 -> 77).
  * Bond features added as edge_attr (EDGE_FEATURE_DIM = 14): bond type,
    conjugation, in-ring, stereo. The encoder consumes these via GINEConv.

Atom features (77-dim total):
  Atom type one-hot (43 + other)          44
  Degree one-hot (0-6)                     7
  Implicit H count one-hot (0-4)           5
  Formal charge one-hot (-2..+2)           5
  Hybridization one-hot (5 + other)        6
  Chirality tag one-hot (3 + other)        4
  Num radical electrons one-hot (0..2+x)   4
  Is aromatic                              1
  Is in ring                               1

Edge features (14-dim total):
  Bond type one-hot (single/double/triple/aromatic/other)  5
  Is conjugated                                            1
  Is in ring                                               1
  Stereo one-hot (none/any/Z/E/cis/trans + other)          7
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
_DEGREES = list(range(7))
_NUM_HS = list(range(5))
_FORMAL_CHARGES = [-2, -1, 0, 1, 2]
_HYBRIDIZATIONS = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "other"]
_CHIRAL_TAGS = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "other"]
_NUM_RADICAL_E = [0, 1, 2, "other"]

_BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "other"]
_BOND_STEREO = ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "other"]

NODE_FEATURE_DIM: int = (
    len(_ATOM_TYPES) + len(_DEGREES) + len(_NUM_HS) + len(_FORMAL_CHARGES)
    + len(_HYBRIDIZATIONS) + len(_CHIRAL_TAGS) + len(_NUM_RADICAL_E)
    + 1  # is_aromatic
    + 1  # is_in_ring
)
EDGE_FEATURE_DIM: int = len(_BOND_TYPES) + 1 + 1 + len(_BOND_STEREO)


def _one_hot(value, choices: list) -> list[int]:
    vec = [0] * len(choices)
    idx = choices.index(value) if value in choices else len(choices) - 1
    vec[idx] = 1
    return vec


def _atom_features(atom) -> list[int]:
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


def _bond_features(bond) -> list[int]:
    btype = str(bond.GetBondType()).split(".")[-1]
    stereo = str(bond.GetStereo()).split(".")[-1]
    return (
        _one_hot(btype, _BOND_TYPES)
        + [int(bond.GetIsConjugated())]
        + [int(bond.IsInRing())]
        + _one_hot(stereo, _BOND_STEREO)
    )


def smiles_to_graph(smiles: str) -> Optional[Data]:
    """Convert a SMILES string to a PyG Data object with edge_attr.

    Returns None if RDKit cannot parse the SMILES.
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

    x = torch.tensor(
        [_atom_features(atom) for atom in mol.GetAtoms()],
        dtype=torch.float,
    )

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
