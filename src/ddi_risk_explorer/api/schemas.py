"""Pydantic request and response schemas for the DDI API."""

from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    smiles_a: str = Field(..., description="SMILES string for drug A", min_length=1)
    smiles_b: str = Field(..., description="SMILES string for drug B", min_length=1)
    drug_name_a: str = Field(default="Drug A", description="Human-readable name for drug A")
    drug_name_b: str = Field(default="Drug B", description="Human-readable name for drug B")
    top_k: int = Field(default=3, ge=1, le=86, description="Number of top predictions to return")

    @field_validator("smiles_a", "smiles_b")
    @classmethod
    def strip_smiles(cls, v: str) -> str:
        return v.strip()


class PredictionItem(BaseModel):
    rank: int
    label_id: int
    probability: float
    interaction_text: str


class PredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    top_predictions: list[PredictionItem]
    disclaimer: str


class BatchPredictRequest(BaseModel):
    pairs: list[PredictRequest] = Field(..., min_length=1, max_length=100)

    model_config = {"json_schema_extra": {"example": {"pairs": [
        {"smiles_a": "CCO", "smiles_b": "CC(=O)Oc1ccccc1C(=O)O", "drug_name_a": "Ethanol", "drug_name_b": "Aspirin"}
    ]}}}


class BatchPredictResponse(BaseModel):
    results: list[dict[str, Any]]
    total: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    dataset: str
    num_classes: int
    architecture: str
    disclaimer: str
    metrics: Optional[dict[str, Any]] = None


# --- Layer 2: TwoSides side-effect prediction ---------------------------


class SideEffectPredictRequest(BaseModel):
    smiles_a: str = Field(..., description="SMILES string for drug A", min_length=1)
    smiles_b: str = Field(..., description="SMILES string for drug B", min_length=1)
    drug_name_a: str = Field(default="Drug A")
    drug_name_b: str = Field(default="Drug B")
    top_k: int = Field(default=10, ge=1, le=2000)
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("smiles_a", "smiles_b")
    @classmethod
    def strip_smiles(cls, v: str) -> str:
        return v.strip()


class SideEffectItem(BaseModel):
    rank: int
    side_effect_id: str
    probability: float
    above_threshold: bool


class SideEffectPredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    top_predictions: list[SideEffectItem]
    decision_threshold: float
    n_above_threshold: int
    label_vocab_size: int
    training_threshold: int
    disclaimer: str
