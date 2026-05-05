#!/usr/bin/env python
"""Export model artifacts and generate sample predictions for the model card.

Usage:
    python scripts/export_artifacts.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.data.loaders import load_drugbank_ddi
from src.ddi_risk_explorer.inference.predictor import DDIPredictor, ModelNotLoadedError
from src.ddi_risk_explorer.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)

SAMPLE_PAIRS = [
    {"smiles_a": "CC(=O)Oc1ccccc1C(=O)O", "drug_name_a": "Aspirin",
     "smiles_b": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "drug_name_b": "Ibuprofen"},
    {"smiles_a": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "drug_name_a": "Caffeine",
     "smiles_b": "CC(C)(C)NCC(O)c1ccc(O)c(O)c1", "drug_name_b": "Salbutamol"},
    {"smiles_a": "OC(=O)[C@@H](N)Cc1ccc(O)cc1", "drug_name_a": "Tyrosine",
     "smiles_b": "NCCCC[C@@H](N)C(=O)O", "drug_name_b": "Lysine"},
]


def main():
    try:
        predictor = DDIPredictor.from_checkpoint()
    except ModelNotLoadedError as e:
        log.error(str(e))
        sys.exit(1)

    # Sample predictions
    settings.sample_predictions_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for pair in SAMPLE_PAIRS:
        result = predictor.predict(
            smiles_a=pair["smiles_a"],
            smiles_b=pair["smiles_b"],
            drug_name_a=pair["drug_name_a"],
            drug_name_b=pair["drug_name_b"],
            top_k=5,
        )
        samples.append(result)
        log.info("  %s + %s -> top label: %s", pair["drug_name_a"], pair["drug_name_b"],
                 result["top_predictions"][0]["interaction_text"][:60] if "top_predictions" in result else "error")

    out_path = settings.sample_predictions_dir / "sample_predictions.json"
    with open(out_path, "w") as f:
        json.dump(samples, f, indent=2)
    log.info("Sample predictions saved to %s", out_path)

    # Load existing metrics and print summary
    metrics_path = settings.metrics_dir / "results.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            data = json.load(f)
        tm = data.get("test_metrics", {})
        bl = data.get("baseline", {})
        print("\n=== Model Card Metrics ===")
        print(f"  Test Accuracy:       {tm.get('accuracy', 'N/A'):.4f}")
        print(f"  Test Top-3 Accuracy: {tm.get('top3_accuracy', 'N/A'):.4f}")
        print(f"  Test Macro-F1:       {tm.get('macro_f1', 'N/A'):.4f}")
        print(f"  Majority Baseline:   {bl.get('majority_accuracy', 'N/A'):.4f}")
    else:
        log.warning("No results.json found. Run evaluate_model.py first.")

    log.info("Export complete.")


if __name__ == "__main__":
    main()
