"""Shared pytest fixtures."""

import sys
from pathlib import Path

# Ensure src is on the path when running pytest from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from torch_geometric.data import Batch


@pytest.fixture(scope="session")
def aspirin_smiles():
    return "CC(=O)Oc1ccccc1C(=O)O"


@pytest.fixture(scope="session")
def ibuprofen_smiles():
    return "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"


@pytest.fixture(scope="session")
def aspirin_graph(aspirin_smiles):
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    return smiles_to_graph(aspirin_smiles)


@pytest.fixture(scope="session")
def ibuprofen_graph(ibuprofen_smiles):
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    return smiles_to_graph(ibuprofen_smiles)


@pytest.fixture(scope="session")
def pair_batch(aspirin_graph, ibuprofen_graph):
    batch_a = Batch.from_data_list([aspirin_graph])
    batch_b = Batch.from_data_list([ibuprofen_graph])
    return batch_a, batch_b


@pytest.fixture(scope="session")
def untrained_model():
    from src.ddi_risk_explorer.models.ddi_model import DDIModel
    model = DDIModel()
    model.eval()
    return model
