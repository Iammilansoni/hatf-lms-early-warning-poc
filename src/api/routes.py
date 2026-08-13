"""API route handlers.

Every route is thin: validate, delegate to :class:`~src.api.repository.HATFRepository`,
shape the response. No authentication - this is a local POC and adding auth would
only get in the way of the two-minute demo.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from src.api.repository import ArtifactMissingError, HATFRepository, StudentNotFoundError
from src.api.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    CohortResponse,
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    PredictRequest,
    RiskTrajectoryResponse,
    StudentSummary,
)
from src.models.predict import PredictionResult

router = APIRouter()

API_VERSION = "0.1.0"


def get_repository(request: Request) -> HATFRepository:
    """Fetch the repository created during application startup."""
    repository = getattr(request.app.state, "repository", None)
    if repository is None:  # pragma: no cover - startup always sets this
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run `make data features train` and restart the API.",
        )
    return repository


def _validate_week(repository: HATFRepository, week: int) -> int:
    low, high = repository.predictor.min_week, repository.predictor.num_weeks
    if not low <= week <= high:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"week must be between {low} and {high}. Week {low} is the earliest point at "
                "which enough history exists for a prediction."
            ),
        )
    return week


def _to_response(repository: HATFRepository, result: PredictionResult) -> PredictionResponse:
    return PredictionResponse(
        **result.to_dict(), responsible_ai_note=repository.responsible_ai_note
    )


def _student_404(student_id: str, repository: HATFRepository) -> HTTPException:
    examples = repository.demo_student_ids[:3] or repository.student_ids[:3]
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Unknown student_id '{student_id}'. Try one of: {', '.join(examples)}.",
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["service"])
def health(request: Request) -> HealthResponse:
    """Service health and model availability."""
    repository = get_repository(request)
    return HealthResponse(**repository.health(), version=API_VERSION)


@router.get("/model-card", tags=["service"])
def model_card(request: Request) -> dict:
    """Model card: architecture, intended use, limitations, fairness and uncertainty summary."""
    repository = get_repository(request)
    try:
        return repository.model_card()
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


@router.post("/predict", response_model=PredictionResponse, tags=["predictions"])
def predict(request: Request, payload: PredictRequest) -> PredictionResponse:
    """Risk assessment for one student, using weeks ``1..week`` only."""
    repository = get_repository(request)
    _validate_week(repository, payload.week)
    try:
        result = repository.predict(payload.student_id, payload.week, mc_samples=payload.mc_samples)
    except StudentNotFoundError as exc:
        raise _student_404(payload.student_id, repository) from exc
    return _to_response(repository, result)


@router.post("/batch_predict", response_model=BatchPredictionResponse, tags=["predictions"])
def batch_predict(request: Request, payload: BatchPredictRequest) -> BatchPredictionResponse:
    """Risk assessments for many students at the same week."""
    repository = get_repository(request)
    _validate_week(repository, payload.week)
    try:
        results = repository.batch_predict(
            payload.student_ids, payload.week, mc_samples=payload.mc_samples
        )
    except StudentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown student_id(s): {exc}",
        ) from exc

    return BatchPredictionResponse(
        week=payload.week,
        count=len(results),
        predictions=[_to_response(repository, result) for result in results],
        responsible_ai_note=repository.responsible_ai_note,
    )


@router.get("/students", tags=["students"])
def list_students(
    request: Request,
    limit: int = Query(default=50, ge=1, le=5000),
    split: str | None = Query(default=None, description="Filter by train / val / test."),
    demo_only: bool = Query(default=False, description="Only the stable demo students."),
) -> dict:
    """List available student identifiers (dashboard support endpoint)."""
    repository = get_repository(request)
    if demo_only:
        ids = repository.demo_student_ids
    elif split:
        context = repository._context  # noqa: SLF001 - internal view, same process
        ids = context.index[context["split"] == split].tolist()
    else:
        ids = repository.student_ids
    return {
        "count": len(ids),
        "returned": min(limit, len(ids)),
        "demo_student_ids": repository.demo_student_ids,
        "student_ids": ids[:limit],
    }


@router.get("/students/{student_id}/risk", response_model=RiskTrajectoryResponse, tags=["students"])
def student_risk(request: Request, student_id: str) -> RiskTrajectoryResponse:
    """Week-by-week risk trajectory for one student."""
    repository = get_repository(request)
    try:
        trajectory = repository.trajectory(student_id)
        context = repository.student_context(student_id)
    except StudentNotFoundError as exc:
        raise _student_404(student_id, repository) from exc

    return RiskTrajectoryResponse(
        student_id=student_id,
        weeks=[r.week for r in trajectory],
        risk_probabilities=[round(r.risk_probability, 4) for r in trajectory],
        risk_levels=[r.risk_level for r in trajectory],
        confidence_scores=[round(r.confidence_score, 4) for r in trajectory],
        uncertainty_stds=[round(r.uncertainty_std, 4) for r in trajectory],
        requires_human_review=[r.requires_human_review for r in trajectory],
        student_context=context,
        responsible_ai_note=repository.responsible_ai_note,
    )


@router.get("/students/{student_id}/timeline", tags=["students"])
def student_timeline(request: Request, student_id: str) -> dict:
    """Raw weekly numbers for one student, in real units.

    What the model is handed before any scaling, alongside the cohort average for
    the same week. Powers the "what does the model actually see?" walkthrough.
    """
    repository = get_repository(request)
    try:
        return repository.student_timeline(student_id)
    except StudentNotFoundError as exc:
        raise _student_404(student_id, repository) from exc


@router.get(
    "/students/{student_id}/explanation", response_model=ExplanationResponse, tags=["students"]
)
def student_explanation(
    request: Request,
    student_id: str,
    week: int = Query(..., ge=2, description="Prediction week to explain."),
) -> ExplanationResponse:
    """Attention-based explanation, behavioural indicators and advisor actions."""
    repository = get_repository(request)
    _validate_week(repository, week)
    try:
        payload = repository.explanation(student_id, week)
    except StudentNotFoundError as exc:
        raise _student_404(student_id, repository) from exc
    return ExplanationResponse(**payload)


# ---------------------------------------------------------------------------
# Cohort and reports
# ---------------------------------------------------------------------------


@router.get("/cohort", response_model=CohortResponse, tags=["cohort"])
def cohort(
    request: Request,
    week: int = Query(..., ge=2),
    risk_level: list[str] | None = Query(default=None, description="Filter: low / medium / high."),
    limit: int = Query(default=500, ge=1, le=5000),
) -> CohortResponse:
    """Cohort risk table at one week (dashboard support endpoint)."""
    repository = get_repository(request)
    _validate_week(repository, week)
    summary = repository.cohort_summary(week)
    frame = repository.cohort(week, risk_levels=risk_level).head(limit)

    students = [
        StudentSummary(
            student_id=row.student_id,
            week=int(row.week),
            risk_probability=round(float(row.risk_probability), 4),
            risk_level=row.risk_level,
            confidence_score=round(float(row.confidence_score), 4),
            uncertainty_std=round(float(row.uncertainty_std), 4),
            requires_human_review=bool(row.requires_human_review),
            course_id=row.course_id,
            gender=row.gender,
            age_group=row.age_group,
            academic_background=row.academic_background,
            split=row.split,
        )
        for row in frame.itertuples()
    ]
    return CohortResponse(**summary, students=students, responsible_ai_note=repository.responsible_ai_note)


@router.get("/metrics", tags=["reports"])
def metrics(request: Request) -> dict:
    """Overall, week-wise, uncertainty and training metrics measured on held-out students."""
    repository = get_repository(request)
    try:
        return repository.metrics()
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/fairness-report", tags=["reports"])
def fairness_report(request: Request) -> dict:
    """Fairness metrics across gender, age group and academic background."""
    repository = get_repository(request)
    try:
        return repository.fairness()
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
