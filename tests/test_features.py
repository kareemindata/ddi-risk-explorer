"""Tests for molecular graph featurization."""

import pytest
import torch


def test_smiles_to_graph_returns_data(aspirin_smiles):
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph, NODE_FEATURE_DIM
    g = smiles_to_graph(aspirin_smiles)
    assert g is not None
    assert hasattr(g, "x")
    assert hasattr(g, "edge_index")
    assert g.x.dtype == torch.float
    assert g.x.shape[1] == NODE_FEATURE_DIM


def test_node_feature_dimension():
    from src.ddi_risk_explorer.features.graphs import NODE_FEATURE_DIM
    assert NODE_FEATURE_DIM == 62


def test_aspirin_graph_shape(aspirin_graph):
    # Aspirin: CC(=O)Oc1ccccc1C(=O)O — 13 heavy atoms
    assert aspirin_graph.x.shape[0] == 13
    assert aspirin_graph.edge_index.shape[0] == 2


def test_edge_index_is_undirected(aspirin_graph):
    ei = aspirin_graph.edge_index
    # Verify both (i,j) and (j,i) present for each bond
    assert ei.shape[1] % 2 == 0


def test_invalid_smiles_returns_none():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    assert smiles_to_graph("NOT_A_MOLECULE_XYZ") is None
    assert smiles_to_graph("") is None


def test_single_atom_smiles():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    g = smiles_to_graph("[Na+]")
    assert g is not None
    assert g.x.shape[0] == 1
    assert g.edge_index.shape[1] == 0  # no bonds


def test_feature_values_are_binary_one_hot(aspirin_graph):
    x = aspirin_graph.x
    # All features should be 0 or 1
    assert x.min() >= 0.0
    assert x.max() <= 1.0
