"""Risk-card JSON schema for DDI Risk Explorer (Pydantic v2).

A risk card describes ONE drug pair: its predicted side-effect risks (where the
molecular-graph model can score), serious-rare highlights, known pharmacovigilance
evidence, representation status, provenance, and the mandatory safety guardrails.
"""
from __future__ import annotations
from pydantic import BaseModel, ConfigDict, Field

DISCLAIMERS = [
    "Not for diagnosis.",
    "Not a clinical decision by itself.",
    "For pharmacovigilance / safety-review triage.",
    "Model predictions require expert review.",
    "Evidence and provenance are shown where available.",
]


class DrugRef(BaseModel):
    query: str = Field(description="the user-supplied name or RxNorm id")
    rxnorm_id: str | None = None
    name: str | None = None
    representation_type: str = Field(
        description="molecular_graph | recovered_single_graph | component_graphs | "
                    "non_graph_biologic | non_graph_electrolyte | non_graph_fallback | unresolved")
    has_graph: bool = False
    resolution_source: str | None = None


class KnownSignal(BaseModel):
    has_known_signal: bool = False
    max_prr: float | None = None
    max_ic025: float | None = None
    n_signal_pairs: int | None = None


class Explanation(BaseModel):
    """Plain-language explanation of a flagged side effect (NOT a calibrated probability)."""
    why_flagged: str
    evidence_summary: str
    model_signal_summary: str
    known_signal_summary: str
    representation_limitations: str
    uncertainty_reason: str
    recommended_review_action: str


class SideEffectRisk(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    meddra_id: str
    name: str
    severity: str
    band: str
    model_score: float | None = Field(default=None, description="model output score, NOT a calibrated probability")
    rank: int | None = None
    serious_rare: bool = False
    known_signal: KnownSignal = Field(default_factory=KnownSignal)
    known_vs_predicted: str = Field(default="predicted_only",
                                    description="predicted_only | predicted_with_known_signal | known_only")
    external_evidence: dict | None = Field(default=None,
                                           description="FAERS/label/PubMed corroboration for this pair+event (review context, not proof)")
    explanation: Explanation | None = None


class RepresentationStatus(BaseModel):
    drug_1: str
    drug_2: str
    pair_predictable: bool
    note: str


class Confidence(BaseModel):
    level: str = Field(description="standard | reduced | unavailable")
    basis: str


class Provenance(BaseModel):
    drug_1_source: str | None = None
    drug_2_source: str | None = None
    notes: list[str] = Field(default_factory=list)


class RiskCard(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    report_id: str | None = None
    model_family: str = "RQ5 full-data no-drop"
    default_model: str = "Stage 2 ASL"
    label_space: str = "full reachable label set"
    tail_preservation: bool = True
    legacy_mode: bool = False
    drug_1: DrugRef
    drug_2: DrugRef
    predicted_side_effects: list[SideEffectRisk] = Field(default_factory=list)
    serious_rare_flags: dict = Field(default_factory=lambda: {"count": 0, "names": []})
    risk_rank: int | None = None
    model_score: float | None = Field(default=None, description="aggregate (max predicted prob)")
    confidence_or_uncertainty: Confidence
    known_vs_predicted: dict = Field(default_factory=dict)
    evidence_sources: list[str] = Field(default_factory=list)
    representation_status: RepresentationStatus
    provenance_summary: Provenance
    evidence_drawer: dict = Field(default_factory=dict)
    review_priority_rationale: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=lambda: list(DISCLAIMERS))
    recommended_review_priority: str = Field(default="low", description="high | medium | low")


class PairRequest(BaseModel):
    drug_1: str
    drug_2: str
    top_k: int = Field(default=15, ge=1, le=50)
    serious_rare_only: bool = False
    legacy_mode: bool = Field(default=False, description="use the legacy frequency-thresholded "
                                                         "Layer-2 model (NOT the product default)")


class MedicationListRequest(BaseModel):
    drugs: list[str] = Field(min_length=2, max_length=12)
    top_k: int = Field(default=8, ge=1, le=50)
    legacy_mode: bool = False


class MedListResponse(BaseModel):
    report_id: str
    n_pairs: int
    ranked_pairs: list[RiskCard]
    summary: dict
    warnings: list[str] = Field(default_factory=lambda: list(DISCLAIMERS))
