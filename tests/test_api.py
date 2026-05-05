"""Tests for the FastAPI endpoints.

Uses TestClient from starlette (bundled with FastAPI).
These tests run against an untrained model injected via monkeypatching
so they do not require a trained checkpoint.
"""

import pytest
import torch
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(untrained_model):
    """TestClient with the model pre-loaded (bypasses checkpoint requirement)."""
    from src.ddi_risk_explorer.api.main import app
    import src.ddi_risk_explorer.api.routes as routes_module
    from src.ddi_risk_explorer.config import ModelConfig
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor

    predictor = DDIPredictor(
        model=untrained_model,
        device=torch.device("cpu"),
        model_config=ModelConfig(),
    )
    routes_module._predictor = predictor

    with TestClient(app) as c:
        yield c

    routes_module._predictor = None


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_model_info(client):
    resp = client.get("/model_info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_classes"] == 86
    assert "disclaimer" in data
    assert "GINE" in data["architecture"]


def test_predict_valid(client):
    resp = client.post("/predict", json={
        "smiles_a": "CC(=O)Oc1ccccc1C(=O)O",
        "smiles_b": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "drug_name_a": "Aspirin",
        "drug_name_b": "Ibuprofen",
        "top_k": 3,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "top_predictions" in data
    assert len(data["top_predictions"]) == 3
    assert "disclaimer" in data
    for pred in data["top_predictions"]:
        assert 1 <= pred["label_id"] <= 86
        assert 0.0 <= pred["probability"] <= 1.0


def test_predict_invalid_smiles(client):
    resp = client.post("/predict", json={
        "smiles_a": "NOT_A_SMILES",
        "smiles_b": "CCO",
    })
    assert resp.status_code == 422


def test_predict_empty_smiles(client):
    resp = client.post("/predict", json={"smiles_a": "", "smiles_b": "CCO"})
    assert resp.status_code == 422


def test_predict_top_k_out_of_range(client):
    resp = client.post("/predict", json={
        "smiles_a": "CCO", "smiles_b": "CCO", "top_k": 0
    })
    assert resp.status_code == 422


def test_predict_batch(client):
    resp = client.post("/predict_batch", json={"pairs": [
        {"smiles_a": "CCO", "smiles_b": "CC(=O)Oc1ccccc1C(=O)O"},
        {"smiles_a": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "smiles_b": "CCO"},
    ]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert len(data["results"]) == 2
