"""Molecular graph featurisation: SMILES -> PyG Data (atoms as nodes, bonds as edges)."""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

# atom vocab (common drug elements); rest -> "other"
_ELEMENTS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34]   # C N O F P S Cl Br I B Si Se
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
        Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
_BOND = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]

def _onehot(v, choices):
    x = [0.0] * (len(choices) + 1)
    x[choices.index(v) if v in choices else -1] = 1.0
    return x


def atom_features(atom) -> list:
    return (_onehot(atom.GetAtomicNum(), _ELEMENTS)
            + _onehot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5])
            + _onehot(max(-2, min(2, atom.GetFormalCharge())), [-2, -1, 0, 1, 2])
            + _onehot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])
            + _onehot(atom.GetHybridization(), _HYB)
            + [float(atom.GetIsAromatic()), float(atom.IsInRing()), float(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)])


def bond_features(bond) -> list:
    return (_onehot(bond.GetBondType(), _BOND)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing()), float(bond.GetStereo() != Chem.BondStereo.STEREONONE)])


# feature dimensions computed from a reference molecule (robust to vocab changes)
_ref = Chem.MolFromSmiles("c1ccccc1C(=O)O")
ATOM_DIM = len(atom_features(_ref.GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(_ref.GetBondWithIdx(0)))


def mol_to_graph(smiles: str) -> Data | None:
    m = Chem.MolFromSmiles(str(smiles))
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in m.GetAtoms()], dtype=torch.float32)
    src, dst, eattr = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        src += [i, j]; dst += [j, i]; eattr += [bf, bf]
    if not src:                                            # single-atom molecule: self-loop
        src, dst, eattr = [0], [0], [[0.0] * BOND_DIM]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(eattr, dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
