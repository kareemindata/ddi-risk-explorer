"""Tests for the v2 DDI model forward pass and predictor."""

import torch
from torch_geometric.data import Batch


def test_model_forward_shape(untrained_model, pair_batch):
    batch_a, batch_b = pair_batch
    with torch.no_grad():
        logits = untrained_model(batch_a, batch_b)
    assert logits.shape == (1, 86)


def test_model_forward_batch_of_two(untrained_model, aspirin_graph, ibuprofen_graph):
    batch_a = Batch.from_data_list([aspirin_graph, ibuprofen_graph])
    batch_b = Batch.from_data_list([ibuprofen_graph, aspirin_graph])
    with torch.no_grad():
        logits = untrained_model(batch_a, batch_b)
    assert logits.shape == (2, 86)


def test_model_encode_shape(untrained_model, aspirin_graph):
    batch = Batch.from_data_list([aspirin_graph])
    with torch.no_grad():
        emb = untrained_model.encode(batch)
    assert emb.shape == (1, 128)


def test_concat_head_also_works(aspirin_graph, ibuprofen_graph):
    from src.ddi_risk_explorer.models.ddi_model import DDIModel
    model = DDIModel(head="concat")
    model.eval()
    batch_a = Batch.from_data_list([aspirin_graph])
    batch_b = Batch.from_data_list([ibuprofen_graph])
    with torch.no_grad():
        logits = model(batch_a, batch_b)
    assert logits.shape == (1, 86)


def test_predict_valid_smiles(untrained_model):
    from src.ddi_risk_explorer.config import ModelConfig
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor

    predictor = DDIPredictor(model=untrained_model, device=torch.device("cpu"), model_config=ModelConfig())
    result = predictor.predict(
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "Aspirin",
        "Ibuprofen",
        top_k=3,
    )
    assert "top_predictions" in result
    assert len(result["top_predictions"]) == 3
    assert "disclaimer" in result

    for pred in result["top_predictions"]:
        assert "rank" in pred
        assert "label_id" in pred
        assert "probability" in pred
        assert "interaction_text" in pred
        assert 0.0 <= pred["probability"] <= 1.0
        assert 1 <= pred["label_id"] <= 86


def test_predict_invalid_smiles(untrained_model):
    from src.ddi_risk_explorer.config import ModelConfig
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor

    predictor = DDIPredictor(model=untrained_model, device=torch.device("cpu"), model_config=ModelConfig())
    result = predictor.predict("NOT_VALID", "CCO")
    assert "error" in result


def test_predict_batch(untrained_model):
    from src.ddi_risk_explorer.config import ModelConfig
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor

    predictor = DDIPredictor(model=untrained_model, device=torch.device("cpu"), model_config=ModelConfig())
    pairs = [
        {"smiles_a": "CC(=O)Oc1ccccc1C(=O)O", "smiles_b": "CCO"},
        {"smiles_a": "INVALID", "smiles_b": "CCO"},
    ]
    results = predictor.predict_batch(pairs, top_k=3)
    assert len(results) == 2
    assert "top_predictions" in results[0]
    assert "error" in results[1]


def test_probabilities_sum_to_one(untrained_model):
    from src.ddi_risk_explorer.config import ModelConfig
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor

    predictor = DDIPredictor(model=untrained_model, device=torch.device("cpu"), model_config=ModelConfig())
    result = predictor.predict("CC(=O)Oc1ccccc1C(=O)O", "CCO", top_k=86)
    total_prob = sum(p["probability"] for p in result["top_predictions"])
    assert abs(total_prob - 1.0) < 0.01
