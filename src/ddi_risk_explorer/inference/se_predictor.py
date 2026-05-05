"""Inference wrapper for the TwoSides side-effect head."""

import logging
from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import Batch

from ..config import settings
from ..features.graphs import smiles_to_graph
from ..models.se_head import TwoSidesModel

log = logging.getLogger(__name__)


class SideEffectModelNotLoadedError(RuntimeError):
    pass


class SideEffectPredictor:
    """Loads a trained TwoSides head + the matching DrugBank encoder."""

    def __init__(
        self,
        model: TwoSidesModel,
        device: torch.device,
        label_vocab: list[str],
        threshold: int,
    ):
        self.model = model
        self.device = device
        self.label_vocab = label_vocab
        self.threshold = threshold
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        head_path: Optional[Path] = None,
        drugbank_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> "SideEffectPredictor":
        head_path = Path(head_path or settings.model_path.parent / "twosides_head.pt")
        drugbank_path = Path(drugbank_path or settings.model_path)

        if not head_path.exists():
            raise SideEffectModelNotLoadedError(
                f"TwoSides head not found at {head_path}. Run the sweep first: "
                "`python scripts/sweep_twosides_thresholds.py`"
            )
        if not drugbank_path.exists():
            raise SideEffectModelNotLoadedError(
                f"DrugBank encoder checkpoint not found at {drugbank_path}."
            )

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        head_ckpt = torch.load(head_path, map_location=device, weights_only=False)
        label_vocab = list(head_ckpt["label_vocab"])
        threshold = int(head_ckpt["threshold"])

        model = TwoSidesModel.from_drugbank_checkpoint(
            checkpoint_path=drugbank_path,
            num_labels=len(label_vocab),
            device=device,
            freeze_encoder=True,
        )
        model.head.load_state_dict(head_ckpt["head_state_dict"])
        model.eval()

        log.info(
            "Loaded TwoSides head: %d labels, threshold=%d", len(label_vocab), threshold,
        )
        return cls(model=model, device=device, label_vocab=label_vocab, threshold=threshold)

    @torch.no_grad()
    def predict(
        self,
        smiles_a: str,
        smiles_b: str,
        drug_name_a: str = "Drug A",
        drug_name_b: str = "Drug B",
        top_k: int = 10,
        threshold_prob: float = 0.5,
    ) -> dict:
        g1 = smiles_to_graph(smiles_a)
        g2 = smiles_to_graph(smiles_b)
        if g1 is None:
            return {"error": f"Could not parse SMILES for drug A: {smiles_a[:60]}"}
        if g2 is None:
            return {"error": f"Could not parse SMILES for drug B: {smiles_b[:60]}"}

        batch_a = Batch.from_data_list([g1]).to(self.device)
        batch_b = Batch.from_data_list([g2]).to(self.device)
        logits = self.model(batch_a, batch_b)
        probs = torch.sigmoid(logits).squeeze(0).cpu()

        top_k = min(top_k, len(self.label_vocab))
        top_probs, top_indices = probs.topk(top_k)

        top_predictions = [
            {
                "rank": rank + 1,
                "side_effect_id": self.label_vocab[idx],
                "probability": round(float(p), 4),
                "above_threshold": bool(p >= threshold_prob),
            }
            for rank, (p, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()))
        ]

        return {
            "drug_a": drug_name_a,
            "drug_b": drug_name_b,
            "top_predictions": top_predictions,
            "decision_threshold": threshold_prob,
            "n_above_threshold": int((probs >= threshold_prob).sum().item()),
            "label_vocab_size": len(self.label_vocab),
            "training_threshold": self.threshold,
            "disclaimer": (
                "TwoSides side-effect predictions are for research and educational "
                "purposes only and must not be used to guide clinical or medical decisions."
            ),
        }
