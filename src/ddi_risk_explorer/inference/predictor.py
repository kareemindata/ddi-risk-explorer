"""Inference wrapper for the trained DDI model.

Example:
    predictor = DDIPredictor.from_checkpoint()
    result = predictor.predict(smiles_a, smiles_b)
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import Batch

from ..config import ModelConfig, settings
from ..data.label_map import LABEL_MAP, get_label_text
from ..features.graphs import smiles_to_graph
from ..models.ddi_model import DDIModel

log = logging.getLogger(__name__)

TOP_K_DEFAULT = 3


class ModelNotLoadedError(RuntimeError):
    pass


class DDIPredictor:
    def __init__(self, model: DDIModel, device: torch.device, model_config: ModelConfig):
        self.model = model
        self.device = device
        self.model_config = model_config
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> "DDIPredictor":
        path = checkpoint_path or settings.model_path
        if not Path(path).exists():
            raise ModelNotLoadedError(
                f"No model checkpoint found at {path}. "
                "Run 'python scripts/train_model.py' first."
            )
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(path, map_location=device)
        cfg_dict = checkpoint.get("model_config", {})
        model_cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if hasattr(ModelConfig, k)}) if cfg_dict else ModelConfig()

        model = DDIModel(
            node_features=model_cfg.node_features,
            hidden_dim=model_cfg.hidden_dim,
            embedding_dim=model_cfg.embedding_dim,
            num_classes=model_cfg.num_classes,
            num_layers=model_cfg.num_layers,
            gat_heads=model_cfg.gat_heads,
            dropout=model_cfg.dropout,
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        log.info("Loaded model from %s (epoch %s)", path, checkpoint.get("epoch", "?"))
        return cls(model=model, device=device, model_config=model_cfg)

    @torch.no_grad()
    def predict(
        self,
        smiles_a: str,
        smiles_b: str,
        drug_name_a: str = "Drug A",
        drug_name_b: str = "Drug B",
        top_k: int = TOP_K_DEFAULT,
    ) -> dict:
        """Predict DDI interaction type(s) for a drug pair.

        Args:
            smiles_a: SMILES string for drug A.
            smiles_b: SMILES string for drug B.
            drug_name_a: Human-readable name for drug A (used in label text).
            drug_name_b: Human-readable name for drug B (used in label text).
            top_k: Number of top predictions to return.

        Returns:
            Dict with keys: top_predictions, raw_probs, error (if any).
        """
        g1 = smiles_to_graph(smiles_a)
        g2 = smiles_to_graph(smiles_b)

        if g1 is None:
            return {"error": f"Could not parse SMILES for drug A: {smiles_a[:60]}"}
        if g2 is None:
            return {"error": f"Could not parse SMILES for drug B: {smiles_b[:60]}"}

        batch_a = Batch.from_data_list([g1]).to(self.device)
        batch_b = Batch.from_data_list([g2]).to(self.device)

        logits = self.model(batch_a, batch_b)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()

        top_k = min(top_k, self.model_config.num_classes)
        top_probs, top_indices = probs.topk(top_k)

        predictions = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            label_id = idx + 1  # shift back to 1-indexed
            predictions.append(
                {
                    "rank": len(predictions) + 1,
                    "label_id": label_id,
                    "probability": round(prob, 4),
                    "interaction_text": get_label_text(label_id, drug_name_a, drug_name_b),
                }
            )

        return {
            "drug_a": drug_name_a,
            "drug_b": drug_name_b,
            "top_predictions": predictions,
            "disclaimer": (
                "This prediction is for research and educational purposes only. "
                "It must not be used to guide clinical or medical decisions."
            ),
        }

    @torch.no_grad()
    def predict_batch(self, pairs: list[dict], top_k: int = TOP_K_DEFAULT) -> list[dict]:
        """Predict DDI for a list of drug pairs.

        Each dict in pairs must have: smiles_a, smiles_b.
        Optionally: drug_name_a, drug_name_b.
        """
        results = []
        for i, pair in enumerate(pairs):
            try:
                result = self.predict(
                    smiles_a=pair["smiles_a"],
                    smiles_b=pair["smiles_b"],
                    drug_name_a=pair.get("drug_name_a", f"Drug A (pair {i+1})"),
                    drug_name_b=pair.get("drug_name_b", f"Drug B (pair {i+1})"),
                    top_k=top_k,
                )
            except Exception as e:
                result = {"error": str(e), "pair_index": i}
            results.append(result)
        return results
