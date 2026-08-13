"""Tests for the HATF model, uncertainty and explanations.

The most important test here is
:func:`test_future_weeks_cannot_influence_an_earlier_prediction`: it overwrites
every week after the prediction week with garbage and requires the output to be
bit-identical. That is the model-side half of the leakage guarantee, and it is
the test that would catch someone "fixing" the causal convolution padding.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.calibration import PlattCalibrator
from src.models.explain import build_indicators, explain_student, occlusion_importance
from src.models.hatf import HATFModel, build_model, enable_mc_dropout
from src.models.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    tune_threshold,
    weekwise_metrics,
)
from src.models.uncertainty import (
    confidence_from_std,
    expected_calibration_error,
    mc_dropout_forward,
    summarise_samples,
)

BATCH, WEEKS, FEATURES = 6, 10, 12


@pytest.fixture(scope="module")
def model(config) -> HATFModel:
    torch.manual_seed(0)
    return build_model(
        num_features=FEATURES,
        config=config.model,
        num_weeks=WEEKS,
        static_cardinalities=[4, 4, 4, 4],
        static_columns=["course_id", "gender", "age_group", "academic_background"],
        sensitive_columns=["gender", "age_group", "academic_background"],
    )


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(BATCH, WEEKS, FEATURES, generator=generator)
    weeks = torch.tensor([2, 3, 5, 7, 10, 4])
    mask = torch.arange(WEEKS)[None, :] < weeks[:, None]
    x = x * mask.unsqueeze(-1)
    static = torch.randint(0, 4, (BATCH, 4), generator=generator)
    return x, mask, static


# ---------------------------------------------------------------------------
# Shapes and structure
# ---------------------------------------------------------------------------


def test_forward_pass_returns_the_expected_shapes(model, batch):
    x, mask, static = batch
    output = model(x, mask, static)

    assert output.logit.shape == (BATCH,)
    assert output.attention.shape == (BATCH, WEEKS)
    assert output.context.shape == (BATCH, model.config.hidden_size)
    assert torch.isfinite(output.logit).all()
    assert ((output.probability >= 0) & (output.probability <= 1)).all()


def test_attention_is_a_distribution_over_observed_weeks_only(model, batch):
    x, mask, static = batch
    attention = model(x, mask, static).attention

    torch.testing.assert_close(attention.sum(dim=1), torch.ones(BATCH), atol=1e-5, rtol=1e-5)
    assert (attention[~mask] == 0).all(), "padded weeks received attention"
    assert (attention >= 0).all()


def test_sensitive_attributes_are_excluded_from_model_inputs_by_default(model):
    used = model.architecture_summary()["static_features_used"]
    assert used == ["course_id"]
    assert model.config.include_sensitive_in_model is False


def test_sensitive_attributes_can_be_enabled_explicitly(config):
    model_config = config.model.model_copy(update={"include_sensitive_in_model": True})
    model = build_model(
        num_features=FEATURES,
        config=model_config,
        num_weeks=WEEKS,
        static_cardinalities=[4, 4, 4, 4],
        static_columns=["course_id", "gender", "age_group", "academic_background"],
        sensitive_columns=["gender", "age_group", "academic_background"],
    )
    assert set(model.architecture_summary()["static_features_used"]) == {
        "course_id",
        "gender",
        "age_group",
        "academic_background",
    }


def test_model_stays_small_enough_for_a_cpu_demo(model):
    assert model.num_parameters < 250_000


# ---------------------------------------------------------------------------
# Adaptive time windows (the paper's headline contribution)
# ---------------------------------------------------------------------------


def test_window_gates_are_a_distribution_over_temporal_scales(model, batch):
    x, mask, static = batch
    output = model(x, mask, static)

    assert output.window_gates is not None
    assert output.window_gates.shape == (BATCH, WEEKS, len(model.config.kernel_sizes))
    torch.testing.assert_close(
        output.window_gates.sum(dim=-1),
        torch.ones(BATCH, WEEKS),
        atol=1e-5,
        rtol=1e-5,
    )
    assert (output.window_gates >= 0).all()


def test_window_gates_adapt_to_the_input(model, batch):
    """A fixed combination would give every student the same window mix."""
    x, mask, static = batch
    usage = model(x, mask, static).mean_window_usage(mask)

    uniform = 1.0 / len(model.config.kernel_sizes)
    spread_between_students = usage.std(dim=0).max().item()
    spread_within_a_student = (usage.max(dim=1).values - usage.min(dim=1).values).mean().item()

    assert spread_between_students > 1e-4, "window gates are identical for every student"
    assert spread_within_a_student > 1e-3, f"window gates never move away from uniform ({uniform})"


def test_disabling_adaptive_windows_gives_uniform_gates(config):
    fixed_config = config.model.model_copy(update={"adaptive_windows": False})
    fixed = build_model(
        num_features=FEATURES,
        config=fixed_config,
        num_weeks=WEEKS,
        static_cardinalities=[4, 4, 4, 4],
        static_columns=["course_id", "gender", "age_group", "academic_background"],
        sensitive_columns=["gender", "age_group", "academic_background"],
    )
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(2, WEEKS, FEATURES, generator=generator)
    mask = torch.ones(2, WEEKS, dtype=torch.bool)

    gates = fixed(x, mask, torch.zeros(2, 4, dtype=torch.long)).window_gates
    expected = 1.0 / len(fixed_config.kernel_sizes)
    torch.testing.assert_close(gates, torch.full_like(gates, expected), atol=1e-6, rtol=1e-6)
    assert fixed.architecture_summary()["adaptive_time_windows"] is False


def test_window_gates_stay_causal(model, batch):
    """The gate reads the current week's features; the future must not reach it."""
    x, mask, static = batch
    model.eval()
    with torch.no_grad():
        baseline = model(x, mask, static).window_gates
        corrupted = x.clone()
        corrupted[~mask] = 99.0
        after = model(corrupted, mask, static).window_gates
    torch.testing.assert_close(baseline, after, atol=1e-6, rtol=1e-6)


def test_window_usage_is_reported_per_student(predictor, demo_student):
    usage = predictor.window_usage(demo_student, predictor.num_weeks)
    assert len(usage) == len(predictor.config.model.kernel_sizes)
    assert sum(item["usage"] for item in usage) == pytest.approx(1.0, abs=1e-3)
    assert {item["scale_weeks"] for item in usage} == set(predictor.config.model.kernel_sizes)


def test_a_sequence_with_no_observed_weeks_is_rejected(model, batch):
    x, mask, static = batch
    mask = torch.zeros_like(mask)
    with pytest.raises(ValueError, match="at least one observed week"):
        model(x, mask, static)


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------


def test_future_weeks_cannot_influence_an_earlier_prediction(model, batch):
    """Overwrite everything after the prediction week; the output must not move."""
    x, mask, static = batch
    model.eval()

    with torch.no_grad():
        baseline = model(x, mask, static).logit

        corrupted = x.clone()
        generator = torch.Generator().manual_seed(99)
        noise = torch.randn(x.shape, generator=generator) * 50.0
        corrupted[~mask] = noise[~mask]

        after = model(corrupted, mask, static).logit

    torch.testing.assert_close(baseline, after, atol=1e-6, rtol=1e-6)


def test_causal_convolution_never_looks_forward(config):
    """Perturbing week t must leave conv outputs at weeks < t untouched."""
    from src.models.hatf import MultiScaleCausalConv

    torch.manual_seed(0)
    conv = MultiScaleCausalConv(FEATURES, 8, [1, 3, 7]).eval()
    x = torch.randn(1, WEEKS, FEATURES)
    mask = torch.ones(1, WEEKS, dtype=torch.bool)

    with torch.no_grad():
        baseline, _ = conv(x, mask)
        perturbed_input = x.clone()
        perturbed_input[0, 6] += 100.0
        perturbed, _ = conv(perturbed_input, mask)

    torch.testing.assert_close(baseline[:, :6], perturbed[:, :6], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(baseline[:, 6], perturbed[:, 6])


def test_truncated_and_padded_inputs_agree(model, batch):
    """A student's week-3 prediction is the same however the tensor is padded."""
    x, _, static = batch
    model.eval()

    short_mask = torch.zeros(1, WEEKS, dtype=torch.bool)
    short_mask[0, :3] = True
    padded = x[:1] * short_mask.unsqueeze(-1)

    with torch.no_grad():
        from_padded = model(padded, short_mask, static[:1]).logit

        longer = torch.cat([padded, torch.randn(1, 5, FEATURES)], dim=1)
        longer_mask = torch.cat([short_mask, torch.zeros(1, 5, dtype=torch.bool)], dim=1)
        longer = longer * longer_mask.unsqueeze(-1)
        from_longer = model(longer, longer_mask, static[:1]).logit

    torch.testing.assert_close(from_padded, from_longer, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------


def test_mc_dropout_produces_varying_predictions(model, batch):
    x, mask, static = batch
    outputs = mc_dropout_forward(model, x, mask, static, n_samples=20, seed=0)

    assert outputs["probabilities"].shape == (20, BATCH)
    assert outputs["attention"].shape == (BATCH, WEEKS)
    assert outputs["deterministic"].shape == (BATCH,)
    assert outputs["probabilities"].std(axis=0).mean() > 0, "dropout was not active at inference"


def test_enable_mc_dropout_only_switches_dropout_layers(model):
    model.eval()
    enable_mc_dropout(model)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            assert module.training
        elif isinstance(module, (torch.nn.LSTM, torch.nn.LayerNorm)):
            assert not module.training


def test_uncertainty_summary_has_every_documented_field():
    samples = np.clip(np.random.default_rng(0).normal(0.6, 0.08, size=(30, 4)), 0, 1)
    estimates = summarise_samples(
        samples, decision_threshold=0.5, uncertainty_review_threshold=0.05, borderline_review_band=0.02
    )

    assert len(estimates) == 4
    for estimate in estimates:
        payload = estimate.to_dict()
        for field in (
            "risk_probability",
            "mean_probability",
            "uncertainty_std",
            "confidence_score",
            "prediction_interval_lower",
            "prediction_interval_upper",
            "requires_human_review",
            "mc_samples",
        ):
            assert field in payload
        assert 0.0 <= payload["confidence_score"] <= 1.0
        assert payload["prediction_interval_lower"] <= payload["risk_probability"]
        assert payload["risk_probability"] <= payload["prediction_interval_upper"]


def test_disagreement_triggers_human_review():
    confident = np.full((30, 1), 0.9)
    uncertain = np.clip(np.random.default_rng(1).normal(0.9, 0.3, size=(30, 1)), 0, 1)

    assert not summarise_samples(confident, 0.5, 0.05, 0.0)[0].requires_human_review
    flagged = summarise_samples(uncertain, 0.5, 0.05, 0.0)[0]
    assert flagged.requires_human_review
    assert "uncertainty" in (flagged.review_reason or "")


def test_borderline_predictions_also_trigger_review():
    borderline = np.full((30, 1), 0.51)
    estimate = summarise_samples(borderline, 0.5, 0.05, 0.05)[0]
    assert estimate.requires_human_review
    assert "threshold" in (estimate.review_reason or "")


def test_confidence_falls_as_spread_grows():
    assert confidence_from_std(0.0) == pytest.approx(1.0)
    assert confidence_from_std(0.5) == pytest.approx(0.0)
    assert confidence_from_std(0.25) == pytest.approx(0.5)
    assert confidence_from_std(2.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Calibration and metrics
# ---------------------------------------------------------------------------


def test_calibration_is_monotonic_and_improves_ece():
    rng = np.random.default_rng(0)
    labels = rng.binomial(1, 0.3, size=2000)
    # Deliberately over-confident probabilities, as class weighting produces.
    raw = np.clip(labels * rng.beta(6, 2, 2000) + (1 - labels) * rng.beta(3, 3, 2000), 1e-4, 1 - 1e-4)

    calibrator = PlattCalibrator.fit(raw, labels)
    calibrated = calibrator(raw)

    order_before = np.argsort(raw)
    order_after = np.argsort(calibrated)
    np.testing.assert_array_equal(order_before, order_after), "calibration must preserve ranking"
    assert expected_calibration_error(calibrated, labels) <= expected_calibration_error(raw, labels) + 1e-6


def test_identity_calibrator_changes_nothing():
    identity = PlattCalibrator.identity()
    probabilities = np.array([0.1, 0.5, 0.9])
    assert identity.is_identity
    np.testing.assert_allclose(identity(probabilities), probabilities, atol=1e-6)
    assert PlattCalibrator.from_dict(None).is_identity


def test_perfect_and_useless_predictions_score_as_expected():
    labels = np.array([0, 0, 1, 1])
    perfect = classification_metrics(labels, np.array([0.01, 0.02, 0.98, 0.99]), 0.5)
    assert perfect["f1_score"] == pytest.approx(1.0)
    assert perfect["auc_roc"] == pytest.approx(1.0)

    inverted = classification_metrics(labels, np.array([0.99, 0.98, 0.02, 0.01]), 0.5)
    assert inverted["auc_roc"] == pytest.approx(0.0)


def test_auc_is_nan_not_zero_when_a_class_is_absent():
    metrics = classification_metrics(np.array([1, 1, 1]), np.array([0.2, 0.6, 0.9]), 0.5)
    assert np.isnan(metrics["auc_roc"])


def test_threshold_tuning_respects_the_capacity_constraint():
    rng = np.random.default_rng(0)
    labels = rng.binomial(1, 0.3, size=600)
    probabilities = np.clip(labels * 0.6 + rng.normal(0.2, 0.2, 600), 0.01, 0.99)

    generous = tune_threshold(labels, probabilities, max_flag_rate=0.95)
    capped = tune_threshold(labels, probabilities, max_flag_rate=0.25)

    assert capped["flag_rate"] <= 0.25 + 1e-9
    assert capped["threshold"] >= generous["threshold"]
    for field in ("threshold", "fbeta", "f1", "precision", "recall", "flag_rate"):
        assert field in capped


def test_weekwise_metrics_are_reported_per_week():
    rng = np.random.default_rng(0)
    weeks = np.repeat([2, 3, 4], 40)
    labels = rng.binomial(1, 0.3, size=120)
    probabilities = rng.uniform(size=120)

    report = weekwise_metrics(labels, probabilities, weeks, threshold=0.5)
    assert set(report) == {"week_2", "week_3", "week_4"}
    assert all(report[k]["n"] == 40 for k in report)


def test_bootstrap_intervals_bracket_the_point_estimate():
    rng = np.random.default_rng(0)
    students = np.repeat(np.arange(60), 5)
    labels = np.repeat(rng.binomial(1, 0.3, size=60), 5)
    probabilities = np.clip(labels * 0.5 + rng.normal(0.25, 0.18, size=300), 0.01, 0.99)

    intervals = bootstrap_confidence_intervals(
        labels, probabilities, students, threshold=0.4, n_boot=200, seed=0
    )
    for name in ("auc_roc", "f1_score", "precision", "recall"):
        stats = intervals[name]
        assert stats["lower"] <= stats["point"] <= stats["upper"]
        assert stats["upper"] - stats["lower"] > 0


# ---------------------------------------------------------------------------
# Explanations (needs the trained checkpoint)
# ---------------------------------------------------------------------------


def test_explanation_contains_every_documented_field(predictor, demo_student):
    week = min(predictor.min_week + 2, predictor.num_weeks)
    explanation = explain_student(predictor, demo_student, week)

    for field in (
        "student_id",
        "week",
        "risk_probability",
        "risk_level",
        "confidence_score",
        "uncertainty_level",
        "top_attention_weeks",
        "top_behavioral_indicators",
        "natural_language_explanation",
        "recommended_actions",
        "responsible_ai_note",
    ):
        assert field in explanation

    assert explanation["risk_level"] in {"low", "medium", "high"}
    assert 0.0 <= explanation["risk_probability"] <= 1.0
    assert explanation["recommended_actions"]
    # Attention is reported over observed weeks only - there is nothing to say
    # about weeks the model was not allowed to see.
    assert len(explanation["attention_weights"]) == week
    assert [item["week"] for item in explanation["attention_weights"]] == list(range(1, week + 1))
    assert sum(item["weight"] for item in explanation["attention_weights"]) == pytest.approx(1.0, abs=1e-3)


def test_explanation_only_cites_weeks_the_model_could_see(predictor, demo_student):
    week = predictor.min_week + 1
    explanation = explain_student(predictor, demo_student, week)
    assert all(item["week"] <= week for item in explanation["top_attention_weeks"])


def test_explanation_language_stays_supportive(predictor, demo_student):
    """Wording is a product requirement, so it gets a test."""
    forbidden = {"doomed", "lost cause", "hopeless", "failure", "bad student", "will fail"}
    for week in (predictor.min_week, predictor.num_weeks):
        explanation = explain_student(predictor, demo_student, week)
        text = (
            explanation["natural_language_explanation"] + " " + " ".join(explanation["recommended_actions"])
        ).lower()
        assert not any(word in text for word in forbidden)


def test_occlusion_importance_covers_every_feature(predictor, processed):
    row = 0
    impacts = occlusion_importance(predictor, row, week=processed.min_prediction_week + 2)
    assert impacts.shape == (processed.num_features,)
    assert np.isfinite(impacts).all()
    assert np.abs(impacts).sum() > 0, "no feature affected the prediction at all"


def test_indicators_are_split_by_direction_and_carry_real_values(predictor, processed):
    week = processed.min_prediction_week + 2
    risk, protective = build_indicators(predictor, 0, week, top_k=4)

    assert len(risk) <= 4 and len(protective) <= 4
    assert all(item["impact_on_risk"] > 0 for item in risk)
    assert all(item["impact_on_risk"] < 0 for item in protective)
    for item in risk + protective:
        assert item["group"] in {"activity", "assessment", "interaction", "temporal"}
        assert "vs" not in item["comparison"]
        assert isinstance(item["observed_display"], str)


def test_indicators_never_contradict_themselves(predictor, processed):
    """A signal shown as raising risk must be on the concerning side of the cohort.

    Without this, occlusion happily produced lines like "late submissions is
    *below* the cohort average, and this contributes to risk" - incoherent to an
    educator, and fatal to their trust in everything else on the page.
    """
    for row in range(min(25, len(processed.student_ids))):
        for week in (processed.min_prediction_week, processed.num_weeks):
            risk, protective = build_indicators(predictor, row, week, top_k=4)

            for item in risk:
                assert item["concerning_side"], (
                    f"{item['label']} presented as raising risk while {item['comparison']} "
                    f"and higher_is_better={item['higher_is_better']}"
                )
            for item in protective:
                assert not item["concerning_side"], (
                    f"{item['label']} presented as protective while on the concerning side"
                )


def test_attention_claims_match_the_actual_distribution(predictor, demo_student):
    """Never assert a "most important week" when attention is effectively flat."""
    from src.models.explain import attention_is_concentrated

    for week in (predictor.min_week, predictor.num_weeks):
        explanation = explain_student(predictor, demo_student, week)
        attention = np.array([w["weight"] for w in explanation["attention_weights"]])

        assert explanation["attention_is_concentrated"] == attention_is_concentrated(attention)
        narrative = explanation["natural_language_explanation"]

        if not explanation["attention_is_concentrated"]:
            assert "most heavily" not in narrative
            assert "evenly" in narrative
        else:
            assert "most heavily" in narrative


def test_uniform_attention_is_not_reported_as_concentrated():
    from src.models.explain import attention_is_concentrated

    assert not attention_is_concentrated(np.full(8, 0.125))
    assert not attention_is_concentrated(np.array([0.199, 0.201, 0.200, 0.200, 0.200]))
    assert attention_is_concentrated(np.array([0.60, 0.10, 0.10, 0.10, 0.10]))


def test_risk_bands_follow_the_operating_threshold(predictor):
    assert predictor.medium_band == pytest.approx(predictor.decision_threshold)
    assert predictor.high_band > predictor.medium_band
    assert predictor.risk_level(predictor.decision_threshold - 0.01) == "low"
    assert predictor.risk_level(predictor.decision_threshold + 0.001) == "medium"
    assert predictor.risk_level(min(predictor.high_band + 0.01, 1.0)) == "high"


def test_predictions_are_reproducible(predictor, demo_student):
    week = predictor.min_week + 1
    first = predictor.predict_one(demo_student, week)
    second = predictor.predict_one(demo_student, week)
    assert first.risk_probability == pytest.approx(second.risk_probability, abs=1e-9)


def test_prediction_week_must_be_in_range(predictor, demo_student):
    with pytest.raises(ValueError):
        predictor.predict_one(demo_student, 1)
    with pytest.raises(ValueError):
        predictor.predict_one(demo_student, predictor.num_weeks + 1)
