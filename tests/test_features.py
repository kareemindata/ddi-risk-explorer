"""Tests for molecular graph featurization (v2: with edge features)."""

import torch


def test_smiles_to_graph_returns_data(aspirin_smiles):
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph, NODE_FEATURE_DIM, EDGE_FEATURE_DIM
    g = smiles_to_graph(aspirin_smiles)
    assert g is not None
    assert hasattr(g, "x")
    assert hasattr(g, "edge_index")
    assert hasattr(g, "edge_attr")
    assert g.x.dtype == torch.float
    assert g.edge_attr.dtype == torch.float
    assert g.x.shape[1] == NODE_FEATURE_DIM
    assert g.edge_attr.shape[1] == EDGE_FEATURE_DIM


def test_node_feature_dimension():
    from src.ddi_risk_explorer.features.graphs import NODE_FEATURE_DIM
    assert NODE_FEATURE_DIM == 77


def test_edge_feature_dimension():
    from src.ddi_risk_explorer.features.graphs import EDGE_FEATURE_DIM
    assert EDGE_FEATURE_DIM == 14


def test_aspirin_graph_shape(aspirin_graph):
    # Aspirin: CC(=O)Oc1ccccc1C(=O)O - 13 heavy atoms
    assert aspirin_graph.x.shape[0] == 13
    assert aspirin_graph.edge_index.shape[0] == 2
    # Each undirected bond -> 2 directed edges
    assert aspirin_graph.edge_attr.shape[0] == aspirin_graph.edge_index.shape[1]


def test_edge_index_is_undirected(aspirin_graph):
    ei = aspirin_graph.edge_index
    assert ei.shape[1] % 2 == 0


def test_invalid_smiles_returns_none():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    assert smiles_to_graph("NOT_A_MOLECULE_XYZ") is None
    assert smiles_to_graph("") is None


def test_single_atom_smiles():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph, EDGE_FEATURE_DIM
    g = smiles_to_graph("[Na+]")
    assert g is not None
    assert g.x.shape[0] == 1
    assert g.edge_index.shape[1] == 0
    assert g.edge_attr.shape == (0, EDGE_FEATURE_DIM)


def test_feature_values_are_binary_one_hot(aspirin_graph):
    x = aspirin_graph.x
    assert x.min() >= 0.0
    assert x.max() <= 1.0


def test_edge_features_binary_one_hot(aspirin_graph):
    ea = aspirin_graph.edge_attr
    assert ea.min() >= 0.0
    assert ea.max() <= 1.0
