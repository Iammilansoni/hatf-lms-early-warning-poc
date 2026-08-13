"""Tests for the REST API.

These run against the real repository through ``TestClient``, so a passing suite
means the model actually loads, serves and explains - not that a mock did.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def test_health_reports_a_loaded_model(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["num_students"] > 0
    assert payload["min_prediction_week"] >= 2
    assert 0.0 < payload["decision_threshold"] < 1.0
    assert payload["medium_band"] <= payload["high_band"]
    assert payload["artifacts_available"]["model_card"] is True


def test_root_points_at_the_docs(api_client):
    payload = api_client.get("/").json()
    assert payload["docs"] == "/docs"
    assert "Synthetic" in payload["note"]


def test_openapi_schema_is_generated(api_client):
    schema = api_client.get("/openapi.json").json()
    for path in (
        "/health",
        "/model-card",
        "/predict",
        "/batch_predict",
        "/metrics",
        "/fairness-report",
        "/students/{student_id}/risk",
        "/students/{student_id}/explanation",
    ):
        assert path in schema["paths"], f"{path} missing from the OpenAPI schema"


def test_model_card_states_the_research_connection_and_limits(api_client):
    card = api_client.get("/model-card").json()

    assert "HATF" in card["model_name"]
    assert "Hybrid Attention-Based Temporal Modeling" in card["research_connection"]["paper_title"]
    assert card["training_data"]["contains_personal_data"] is False
    assert card["intended_use"]["human_in_the_loop"] is True
    assert card["limitations"]
    assert card["out_of_scope_use"]
    assert "decision-support" in card["responsible_ai_note"]


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


def test_predict_returns_the_documented_schema(api_client, demo_student):
    response = api_client.post("/predict", json={"student_id": demo_student, "week": 4})
    assert response.status_code == 200

    payload = response.json()
    assert payload["student_id"] == demo_student
    assert payload["week"] == 4
    assert 0.0 <= payload["risk_probability"] <= 1.0
    assert payload["risk_level"] in {"low", "medium", "high"}
    assert 0.0 <= payload["confidence_score"] <= 1.0
    assert payload["uncertainty_std"] >= 0.0
    assert payload["uncertainty_level"] in {"low", "moderate", "high"}
    assert isinstance(payload["requires_human_review"], bool)
    assert (
        payload["prediction_interval_lower"]
        <= payload["risk_probability"]
        <= payload["prediction_interval_upper"]
    )
    assert payload["responsible_ai_note"]


def test_predict_rejects_weeks_outside_the_supported_range(api_client, demo_student):
    too_early = api_client.post("/predict", json={"student_id": demo_student, "week": 1})
    assert too_early.status_code == 422

    too_late = api_client.post("/predict", json={"student_id": demo_student, "week": 999})
    assert too_late.status_code == 422
    assert "week must be between" in too_late.json()["detail"]


def test_unknown_student_returns_a_helpful_404(api_client):
    response = api_client.post("/predict", json={"student_id": "NOT_A_STUDENT", "week": 4})
    assert response.status_code == 404

    detail = response.json()["detail"]
    assert "NOT_A_STUDENT" in detail
    assert "Try one of" in detail, "the error should suggest a valid id"


def test_batch_predict_returns_one_row_per_student(api_client):
    ids = api_client.get("/students", params={"limit": 5}).json()["student_ids"]
    response = api_client.post("/batch_predict", json={"student_ids": ids, "week": 5})
    assert response.status_code == 200

    payload = response.json()
    assert payload["count"] == len(ids)
    assert [p["student_id"] for p in payload["predictions"]] == ids
    assert all(p["week"] == 5 for p in payload["predictions"])


def test_batch_predict_reports_unknown_ids(api_client, demo_student):
    response = api_client.post(
        "/batch_predict", json={"student_ids": [demo_student, "GHOST_1"], "week": 5}
    )
    assert response.status_code == 404
    assert "GHOST_1" in response.json()["detail"]


def test_batch_predict_rejects_an_empty_list(api_client):
    assert api_client.post("/batch_predict", json={"student_ids": [], "week": 5}).status_code == 422


def test_predictions_agree_between_single_and_batch(api_client, demo_student):
    single = api_client.post("/predict", json={"student_id": demo_student, "week": 4}).json()
    batch = api_client.post(
        "/batch_predict", json={"student_ids": [demo_student], "week": 4}
    ).json()["predictions"][0]
    assert single["risk_probability"] == pytest.approx(batch["risk_probability"], abs=1e-6)


# ---------------------------------------------------------------------------
# Students
# ---------------------------------------------------------------------------


def test_risk_trajectory_spans_every_supported_week(api_client, demo_student):
    health = api_client.get("/health").json()
    payload = api_client.get(f"/students/{demo_student}/risk").json()

    expected = list(range(health["min_prediction_week"], health["num_weeks"] + 1))
    assert payload["weeks"] == expected
    assert len(payload["risk_probabilities"]) == len(expected)
    assert len(payload["risk_levels"]) == len(expected)
    assert len(payload["confidence_scores"]) == len(expected)
    assert all(0.0 <= p <= 1.0 for p in payload["risk_probabilities"])
    assert payload["student_context"]["split"] in {"train", "val", "test"}


def test_trajectory_matches_pointwise_prediction(api_client, demo_student):
    """The two endpoints must agree to well within the uncertainty they report.

    They are not bit-identical: Monte Carlo Dropout draws fresh masks per batch,
    and the two routes batch differently (a whole trajectory vs a single week).
    That residual wobble is exactly what ``uncertainty_std`` exists to express,
    so the assertion is stated in those units rather than as a magic tolerance.
    """
    trajectory = api_client.get(f"/students/{demo_student}/risk").json()
    week = trajectory["weeks"][2]
    expected = trajectory["risk_probabilities"][2]

    single = api_client.post("/predict", json={"student_id": demo_student, "week": week}).json()
    difference = abs(single["risk_probability"] - expected)

    assert difference <= max(single["uncertainty_std"], 0.02), (
        f"routes disagree by {difference:.4f}, more than the reported uncertainty "
        f"{single['uncertainty_std']:.4f}"
    )
    assert single["risk_level"] == trajectory["risk_levels"][2]


def test_explanation_returns_the_documented_schema(api_client, demo_student):
    response = api_client.get(f"/students/{demo_student}/explanation", params={"week": 5})
    assert response.status_code == 200
    payload = response.json()

    assert payload["student_id"] == demo_student
    assert payload["week"] == 5
    assert payload["top_attention_weeks"]
    assert all(item["week"] <= 5 for item in payload["top_attention_weeks"])
    assert payload["natural_language_explanation"]
    assert payload["recommended_actions"]
    assert payload["responsible_ai_note"]
    assert payload["method_note"]

    for indicator in payload["top_behavioral_indicators"]:
        assert indicator["group"] in {"activity", "assessment", "interaction", "temporal"}
        assert indicator["impact_on_risk"] > 0
        assert indicator["label"]
        assert indicator["concerning_side"] is True

    # Adaptive time windows are surfaced alongside the rest of the explanation.
    usage = payload["temporal_window_usage"]
    assert usage, "adaptive window usage missing from the explanation payload"
    assert sum(item["usage"] for item in usage) == pytest.approx(1.0, abs=1e-3)


def test_explanation_requires_a_week(api_client, demo_student):
    assert api_client.get(f"/students/{demo_student}/explanation").status_code == 422


def test_explanation_for_an_unknown_student_is_a_404(api_client):
    response = api_client.get("/students/NOBODY/explanation", params={"week": 4})
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Cohort and reports
# ---------------------------------------------------------------------------


def test_cohort_summary_counts_add_up(api_client):
    payload = api_client.get("/cohort", params={"week": 5, "limit": 5000}).json()
    total = payload["high_risk_count"] + payload["medium_risk_count"] + payload["low_risk_count"]

    assert total == payload["total_students"]
    assert len(payload["students"]) == payload["total_students"]
    assert 0.0 <= payload["average_risk"] <= 1.0

    probabilities = [s["risk_probability"] for s in payload["students"]]
    assert probabilities == sorted(probabilities, reverse=True), "cohort should be risk-sorted"


def test_cohort_can_be_filtered_by_risk_band(api_client):
    payload = api_client.get("/cohort", params={"week": 5, "risk_level": ["high"]}).json()
    assert all(s["risk_level"] == "high" for s in payload["students"])


def test_metrics_expose_overall_weekwise_and_uncertainty(api_client):
    metrics = api_client.get("/metrics").json()
    assert {"overall", "weekwise", "uncertainty", "training"} <= set(metrics)

    pooled = metrics["overall"]["pooled_all_weeks"]
    for name in ("accuracy", "precision", "recall", "f1_score", "auc_roc"):
        assert name in pooled
        assert 0.0 <= pooled[name] <= 1.0

    weeks = metrics["weekwise"]["weeks"]
    assert len(weeks) >= 2
    for week_metrics in weeks.values():
        assert week_metrics["week"] >= metrics["weekwise"]["min_prediction_week"]

    uncertainty = metrics["uncertainty"]
    assert uncertainty["mc_samples"] >= 1
    assert 0.0 <= uncertainty["mean_confidence"] <= 1.0
    assert 0.0 <= uncertainty["expected_calibration_error"] <= 1.0


def test_metrics_include_bootstrap_confidence_intervals(api_client):
    intervals = api_client.get("/metrics").json()["overall"]["confidence_intervals_95"]
    for name in ("auc_roc", "f1_score"):
        stats = intervals[name]
        assert stats["lower"] <= stats["point"] <= stats["upper"]


def test_fairness_report_covers_every_sensitive_attribute(api_client):
    report = api_client.get("/fairness-report").json()
    assert set(report["attributes"]) == {"gender", "age_group", "academic_background"}

    for attribute in report["attributes"].values():
        assert attribute["groups"]
        for group in attribute["groups"].values():
            assert 0.0 <= group["positive_prediction_rate"] <= 1.0
            assert isinstance(group["reliable"], bool)

    assert 0.0 <= report["summary"]["worst_demographic_parity_difference"] <= 1.0
    assert report["interpretation_note"]


def test_no_authentication_is_required(api_client):
    """A local POC should never ask a reviewer to obtain a token."""
    for path in ("/health", "/model-card", "/metrics", "/fairness-report"):
        assert api_client.get(path).status_code == 200
