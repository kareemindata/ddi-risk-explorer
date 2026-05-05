"""FastAPI route handlers for the DDI Risk Explorer API."""

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import settings
from ..inference.predictor import DDIPredictor, ModelNotLoadedError
from ..inference.se_predictor import SideEffectModelNotLoadedError, SideEffectPredictor
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    SideEffectPredictRequest,
    SideEffectPredictResponse,
)

log = logging.getLogger(__name__)

router = APIRouter()

_predictor: DDIPredictor | None = None
_se_predictor: SideEffectPredictor | None = None


def get_predictor() -> DDIPredictor:
    global _predictor
    if _predictor is None:
        try:
            _predictor = DDIPredictor.from_checkpoint()
        except ModelNotLoadedError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            log.exception("Failed to load model")
            raise HTTPException(status_code=500, detail=f"Model load error: {e}")
    return _predictor


def get_se_predictor() -> SideEffectPredictor:
    global _se_predictor
    if _se_predictor is None:
        try:
            _se_predictor = SideEffectPredictor.from_checkpoint()
        except SideEffectModelNotLoadedError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            log.exception("Failed to load TwoSides head")
            raise HTTPException(status_code=500, detail=f"SE model load error: {e}")
    return _se_predictor


def is_model_loaded() -> bool:
    return Path(settings.model_path).exists()


def is_se_model_loaded() -> bool:
    return (settings.model_path.parent / "twosides_head.pt").exists()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    return HealthResponse(status="ok", model_loaded=is_model_loaded())


@router.get("/model_info", response_model=ModelInfoResponse, tags=["system"])
def model_info():
    metrics = None
    metrics_path = settings.metrics_dir / "results.json"
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                data = json.load(f)
            m = data.get("test_metrics", {})
            metrics = {
                "test_accuracy": m.get("accuracy"),
                "test_top3_accuracy": m.get("top3_accuracy"),
                "test_macro_f1": m.get("macro_f1"),
                "majority_baseline_accuracy": data.get("baseline", {}).get("majority_accuracy"),
            }
        except Exception:
            pass

    return ModelInfoResponse(
        model_name="DDI Risk Explorer",
        dataset="DrugBank DDI (via PyTDC) — 191,808 drug pairs, 86 interaction classes",
        num_classes=86,
        architecture="Edge-aware GINEConv (4 layers, shared encoder) + bilinear co-attention pair head",
        disclaimer=(
            "This model is for research and educational purposes only. "
            "It has not been clinically validated and must not be used "
            "to guide medical or clinical decisions."
        ),
        metrics=metrics,
    )


@router.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest):
    predictor = get_predictor()
    result = predictor.predict(
        smiles_a=request.smiles_a,
        smiles_b=request.smiles_b,
        drug_name_a=request.drug_name_a,
        drug_name_b=request.drug_name_b,
        top_k=request.top_k,
    )
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@router.post("/predict_batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(request: BatchPredictRequest):
    predictor = get_predictor()
    pairs = [p.model_dump() for p in request.pairs]
    results = predictor.predict_batch(pairs)
    return BatchPredictResponse(results=results, total=len(results))


@router.post(
    "/predict_side_effects",
    response_model=SideEffectPredictResponse,
    tags=["inference"],
)
def predict_side_effects(request: SideEffectPredictRequest):
    """Layer 2: TwoSides multi-label side-effect prediction.

    Returns per-side-effect probabilities for the trained vocabulary at the
    deployed frequency threshold. Decoupled from `/predict` which returns
    DrugBank's 86-class relation type — both endpoints can be queried in
    parallel for the same drug pair.
    """
    se_predictor = get_se_predictor()
    result = se_predictor.predict(
        smiles_a=request.smiles_a,
        smiles_b=request.smiles_b,
        drug_name_a=request.drug_name_a,
        drug_name_b=request.drug_name_b,
        top_k=request.top_k,
        threshold_prob=request.decision_threshold,
    )
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result
