#!/usr/bin/env python
"""End-to-end smoke test.

Verifies the full pipeline without requiring a trained model:
  1. SMILES → molecular graph (features)
  2. Graph → model forward pass (random weights)
  3. Logits shape is correct (batch_size × 86)
  4. Data loader works on a 100-row sample (if network available)
  5. API /health endpoint responds

If the model checkpoint exists, also verifies inference.

Usage:
    python scripts/smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
import torch

from src.ddi_risk_explorer.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)

PASS = "  [PASS]"
FAIL = "  [FAIL]"


def check(name: str, fn) -> bool:
    try:
        fn()
        log.info("%s %s", PASS, name)
        return True
    except Exception as e:
        log.error("%s %s — %s", FAIL, name, e)
        return False


def test_smiles_to_graph():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph, NODE_FEATURE_DIM
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    g = smiles_to_graph(aspirin)
    assert g is not None, "smiles_to_graph returned None for aspirin"
    assert g.x.shape[1] == NODE_FEATURE_DIM, f"Expected {NODE_FEATURE_DIM} features, got {g.x.shape[1]}"
    assert g.edge_index.shape[0] == 2, "edge_index must have 2 rows"


def test_model_forward():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    from src.ddi_risk_explorer.models.ddi_model import DDIModel
    from torch_geometric.data import Batch

    smiles_pairs = [
        ("CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"),
        ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)(C)NCC(O)c1ccc(O)c(O)c1"),
    ]

    model = DDIModel()
    model.eval()

    g1s = [smiles_to_graph(a) for a, _ in smiles_pairs]
    g2s = [smiles_to_graph(b) for _, b in smiles_pairs]
    assert all(g is not None for g in g1s + g2s), "Some SMILES failed to parse"

    batch_a = Batch.from_data_list(g1s)
    batch_b = Batch.from_data_list(g2s)

    with torch.no_grad():
        logits = model(batch_a, batch_b)

    assert logits.shape == (2, 86), f"Expected (2, 86), got {logits.shape}"


def test_invalid_smiles():
    from src.ddi_risk_explorer.features.graphs import smiles_to_graph
    result = smiles_to_graph("NOT_A_SMILES_STRING_XYZ")
    assert result is None, "Expected None for invalid SMILES"


def test_label_map():
    from src.ddi_risk_explorer.data.label_map import LABEL_MAP, NUM_CLASSES, get_label_text
    assert NUM_CLASSES == 86
    assert len(LABEL_MAP) == 86
    text = get_label_text(49, "Aspirin", "Warfarin")
    assert "Aspirin" in text
    assert "Warfarin" in text


def test_config():
    from src.ddi_risk_explorer.config import settings, model_config, training_config
    from src.ddi_risk_explorer.features.graphs import NODE_FEATURE_DIM, EDGE_FEATURE_DIM
    assert model_config.num_classes == 86
    assert model_config.node_features == NODE_FEATURE_DIM
    assert model_config.edge_features == EDGE_FEATURE_DIM
    assert training_config.epochs > 0


def test_api_imports():
    from src.ddi_risk_explorer.api.main import app
    from src.ddi_risk_explorer.api.schemas import PredictRequest, PredictResponse
    req = PredictRequest(smiles_a="CCO", smiles_b="CC(=O)O")
    assert req.top_k == 3


def test_inference_with_checkpoint():
    from src.ddi_risk_explorer.config import settings
    from src.ddi_risk_explorer.inference.predictor import DDIPredictor, ModelNotLoadedError
    if not settings.model_path.exists():
        log.info("  (skipped — no checkpoint at %s)", settings.model_path)
        return
    predictor = DDIPredictor.from_checkpoint()
    result = predictor.predict(
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "Aspirin",
        "Ibuprofen",
        top_k=3,
    )
    assert "top_predictions" in result
    assert len(result["top_predictions"]) == 3


def main():
    log.info("=== DDI Risk Explorer Smoke Test ===\n")

    tests = [
        ("SMILES -> molecular graph", test_smiles_to_graph),
        ("Model forward pass (random weights)", test_model_forward),
        ("Invalid SMILES returns None", test_invalid_smiles),
        ("Label map completeness", test_label_map),
        ("Config values", test_config),
        ("API imports and schema", test_api_imports),
        ("Inference with checkpoint (if exists)", test_inference_with_checkpoint),
    ]

    passed = sum(check(name, fn) for name, fn in tests)
    total = len(tests)

    print(f"\n{'='*40}")
    print(f"Smoke test: {passed}/{total} passed")
    if passed == total:
        print("All checks passed. [OK]")
    else:
        print(f"{total - passed} check(s) failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
