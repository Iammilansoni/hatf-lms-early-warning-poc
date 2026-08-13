"""Pydantic request/response models.

These types are the API contract and they generate the OpenAPI docs at ``/docs``,
so the field descriptions here are what a reviewer reads first.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Request a risk assessment for one student at one week."""

    student_id: str = Field(..., description="Student identifier, e.g. 'student_high_risk_001'.")
    week: int = Field(..., ge=2, description="Prediction week. Only weeks 1..week are used.")
    mc_samples: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="Override the number of Monte Carlo Dropout passes.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{"student_id": "student_high_risk_001", "week": 5}]
        }
    }


class BatchPredictRequest(BaseModel):
    """Request risk assessments for several students at the same week."""

    student_ids: list[str] = Field(..., min_length=1, max_length=2000)
    week: int = Field(..., ge=2)
    mc_samples: int | None = Field(default=None, ge=1, le=200)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "student_ids": [
                        "student_high_risk_001",
                        "student_medium_risk_001",
                        "student_low_risk_001",
                    ],
                    "week": 5,
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Service and model availability."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    profile: str
    num_students: int
    num_weeks: int
    min_prediction_week: int
    decision_threshold: float = Field(..., description="Probability at or above which a student is flagged.")
    medium_band: float = Field(..., description="Lower edge of the medium risk band.")
    high_band: float = Field(..., description="Lower edge of the high risk band.")
    uncertainty_review_threshold: float
    mc_samples: int
    artifacts_available: dict[str, bool]
    version: str


class PredictionResponse(BaseModel):
    """A single risk assessment."""

    student_id: str
    week: int
    risk_probability: float = Field(..., description="MC-dropout mean probability of dropout.")
    risk_level: RiskLevel = Field(..., description="Presentation band: low / medium / high.")
    confidence_score: float = Field(..., description="1 - (MC std / 0.5), clipped to [0, 1].")
    uncertainty_std: float = Field(..., description="Std deviation across stochastic passes.")
    uncertainty_level: Literal["low", "moderate", "high"]
    prediction_interval_lower: float
    prediction_interval_upper: float
    requires_human_review: bool
    review_reason: str | None = None
    responsible_ai_note: str


class BatchPredictionResponse(BaseModel):
    """Several risk assessments at one week."""

    week: int
    count: int
    predictions: list[PredictionResponse]
    responsible_ai_note: str


class RiskTrajectoryResponse(BaseModel):
    """A student's week-by-week risk trajectory."""

    student_id: str
    weeks: list[int]
    risk_probabilities: list[float]
    risk_levels: list[RiskLevel]
    confidence_scores: list[float]
    uncertainty_stds: list[float]
    requires_human_review: list[bool]
    student_context: dict[str, object]
    responsible_ai_note: str


class AttentionWeek(BaseModel):
    """One week's attention weight."""

    week: int
    attention_weight: float


class BehavioralIndicator(BaseModel):
    """One behavioural signal and its measured effect on the prediction."""

    feature: str
    label: str
    group: Literal["activity", "assessment", "interaction", "temporal"]
    unit: str
    impact_on_risk: float
    direction: str
    observed_value: float
    cohort_average: float
    observed_display: str
    cohort_display: str
    comparison: str
    window: str
    higher_is_better: bool
    concerning_side: bool = Field(
        ..., description="Whether the student's value sits on the concerning side of the cohort."
    )


class TemporalWindowUsage(BaseModel):
    """How much the adaptive-window gate leaned on one temporal scale."""

    scale_weeks: int
    label: str
    usage: float = Field(..., description="Share of the gate mass, averaged over observed weeks.")


class ExplanationResponse(BaseModel):
    """Full explanation payload for one student at one week."""

    student_id: str
    week: int
    risk_probability: float
    risk_level: RiskLevel
    confidence_score: float
    uncertainty_std: float
    uncertainty_level: str
    requires_human_review: bool
    review_reason: str | None = None
    decision_threshold: float
    top_attention_weeks: list[AttentionWeek]
    attention_is_concentrated: bool = Field(
        ...,
        description=(
            "False when attention is effectively uniform across weeks, in which case "
            "'top' weeks should not be presented as a finding."
        ),
    )
    attention_spread: float = Field(..., description="Max minus min attention weight.")
    attention_weights: list[dict[str, float]]
    temporal_window_usage: list[TemporalWindowUsage] = Field(
        default_factory=list,
        description="Adaptive time windows: which temporal scale the model read this student through.",
    )
    top_behavioral_indicators: list[BehavioralIndicator]
    protective_indicators: list[BehavioralIndicator]
    natural_language_explanation: str
    recommended_actions: list[str]
    method_note: str
    responsible_ai_note: str


class StudentSummary(BaseModel):
    """Cohort-table row for one student at the selected week."""

    student_id: str
    week: int
    risk_probability: float
    risk_level: RiskLevel
    confidence_score: float
    uncertainty_std: float
    requires_human_review: bool
    course_id: str
    gender: str
    age_group: str
    academic_background: str
    split: str


class CohortResponse(BaseModel):
    """Cohort-level view used by the dashboard's overview page."""

    week: int
    total_students: int
    average_risk: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    review_count: int
    decision_threshold: float
    students: list[StudentSummary]
    responsible_ai_note: str


class ErrorResponse(BaseModel):
    """Structured error body."""

    detail: str
    hint: str | None = None
