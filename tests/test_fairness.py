"""Tests for fairness measurement and the fairness regulariser.

Fairness metrics are computed on hand-built examples with known answers, so the
tests catch a sign error or an off-by-one in the confusion counts rather than
just asserting that a number came back.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.fairness import (
    attribute_report,
    batch_demographic_parity_penalty,
    counterfactual_invariance,
    fairness_report,
    group_confusion,
    individual_fairness_consistency,
)


def test_confusion_rates_on_a_hand_checked_example():
    #                 y_true: 1  1  1  0  0  0
    #                 y_pred: 1  1  0  1  0  0
    # tp=2, fn=1, fp=1, tn=2
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])
    metrics = group_confusion(y_true, y_pred)

    assert metrics["n"] == 6
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert metrics["positive_prediction_rate"] == pytest.approx(0.5)
    assert metrics["true_positive_rate"] == pytest.approx(2 / 3)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["f1_score"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == pytest.approx(4 / 6)


def test_empty_confusion_cells_yield_nan_not_zero():
    """A rate with no denominator is undefined; reporting 0.0 would be a lie."""
    metrics = group_confusion(np.array([0, 0]), np.array([0, 0]))
    assert np.isnan(metrics["precision"])
    assert np.isnan(metrics["true_positive_rate"])
    assert metrics["false_positive_rate"] == pytest.approx(0.0)


def test_demographic_parity_difference_matches_the_manual_calculation():
    # Group A: 4 of 4 flagged (rate 1.0). Group B: 1 of 4 flagged (rate 0.25).
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    report = attribute_report(y_true, y_pred, groups, min_group_size=1)
    assert report["groups"]["A"]["positive_prediction_rate"] == pytest.approx(1.0)
    assert report["groups"]["B"]["positive_prediction_rate"] == pytest.approx(0.25)
    assert report["demographic_parity_difference"] == pytest.approx(0.75)
    assert report["demographic_parity_ratio"] == pytest.approx(0.25)


def test_equalized_odds_gaps_are_the_worst_of_tpr_and_fpr():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    report = attribute_report(y_true, y_pred, groups, min_group_size=1)
    # A: TPR 1.0, FPR 1.0.  B: TPR 0.5, FPR 0.0.
    assert report["equalized_odds_tpr_difference"] == pytest.approx(0.5)
    assert report["equalized_odds_fpr_difference"] == pytest.approx(1.0)
    assert report["equalized_odds_difference"] == pytest.approx(1.0)


def test_a_perfectly_fair_classifier_reports_zero_gaps():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = y_true.copy()
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    report = attribute_report(y_true, y_pred, groups, min_group_size=1)
    assert report["demographic_parity_difference"] == pytest.approx(0.0)
    assert report["equalized_odds_difference"] == pytest.approx(0.0)


def test_small_groups_are_flagged_and_excluded_from_headline_gaps():
    y_true = np.array([1, 0] * 10 + [1, 0])
    y_pred = np.array([1, 1] * 10 + [0, 0])
    groups = np.array(["big"] * 20 + ["tiny"] * 2)

    report = attribute_report(y_true, y_pred, groups, min_group_size=10)
    assert report["groups"]["big"]["reliable"] is True
    assert report["groups"]["tiny"]["reliable"] is False
    assert report["n_reliable_groups"] == 1
    # Only one reliable group, so the gap falls back to all groups and says so.
    assert report["gaps_computed_over"] == "all groups"


def test_equalized_odds_ratio_is_reported_alongside_the_difference():
    """The paper reports a ratio (1.0 is perfect); we report both scales."""
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    report = attribute_report(y_true, y_pred, groups, min_group_size=1)
    # A: TPR 1.0, FPR 1.0.  B: TPR 0.5, FPR 0.0.
    assert report["equalized_odds_tpr_ratio"] == pytest.approx(0.5)
    assert report["equalized_odds_fpr_ratio"] == pytest.approx(0.0)
    assert report["equalized_odds_ratio"] == pytest.approx(0.0)


def test_a_fair_classifier_scores_near_one_on_the_ratio():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    groups = np.array(["A"] * 4 + ["B"] * 4)
    report = attribute_report(y_true, y_true.copy(), groups, min_group_size=1)
    assert report["equalized_odds_tpr_ratio"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Individual fairness
# ---------------------------------------------------------------------------


def test_consistency_is_perfect_when_every_prediction_is_identical():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 5))
    predictions = np.full(60, 0.4)

    result = individual_fairness_consistency(features, predictions, n_neighbours=5)
    assert result["consistency"] == pytest.approx(1.0)
    assert result["mean_neighbour_deviation"] == pytest.approx(0.0)


def test_consistency_falls_when_similar_students_get_different_scores():
    rng = np.random.default_rng(0)
    # Two tight clusters; predictions assigned at random within them.
    features = np.vstack([rng.normal(0, 0.01, (40, 3)), rng.normal(10, 0.01, (40, 3))])
    smooth = np.concatenate([np.full(40, 0.2), np.full(40, 0.8)])
    noisy = rng.uniform(size=80)

    assert (
        individual_fairness_consistency(features, smooth)["consistency"]
        > individual_fairness_consistency(features, noisy)["consistency"]
    )


def test_consistency_is_nan_on_a_cohort_too_small_to_have_neighbours():
    result = individual_fairness_consistency(np.zeros((3, 2)), np.zeros(3), n_neighbours=5)
    assert np.isnan(result["consistency"])


def test_counterfactual_invariance_detects_a_model_that_uses_the_attribute():
    static = np.zeros((20, 2), dtype=np.int64)
    static[:, 1] = np.arange(20) % 3

    # A model that ignores column 1 is invariant; one that reads it is not.
    blind = counterfactual_invariance(
        lambda s: np.full(len(s), 0.5), static, [1], vocab_sizes=[2, 3]
    )
    biased = counterfactual_invariance(
        lambda s: s[:, 1].astype(float) / 3.0, static, [1], vocab_sizes=[2, 3]
    )

    assert blind["satisfied"] is True
    assert blind["max_prediction_change"] == pytest.approx(0.0)
    assert biased["satisfied"] is False
    assert biased["max_prediction_change"] > 0.1


def test_shipped_model_is_counterfactually_invariant(config):
    """Sensitive attributes are excluded from inputs - verified, not assumed."""
    import json

    from src.utils.config import abs_path

    path = abs_path(config.paths.fairness_dir) / "fairness_report.json"
    if not path.exists():
        pytest.skip("Fairness report not found. Run `make train` first.")

    individual = json.loads(path.read_text(encoding="utf-8"))["individual_fairness"]
    assert individual["counterfactual"]["satisfied"] is True
    assert individual["counterfactual"]["max_prediction_change"] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 <= individual["consistency"] <= 1.0


def test_full_report_covers_every_attribute_and_summarises_the_worst():
    rng = np.random.default_rng(0)
    n = 300
    y_true = rng.binomial(1, 0.3, size=n)
    y_prob = np.clip(y_true * 0.4 + rng.normal(0.3, 0.2, size=n), 0.01, 0.99)
    sensitive = {
        "gender": rng.choice(["female", "male"], size=n),
        "age_group": rng.choice(["18_to_21", "over_30"], size=n),
    }

    report = fairness_report(y_true, y_prob, sensitive, decision_threshold=0.4, min_group_size=20)

    assert set(report["attributes"]) == {"gender", "age_group"}
    assert report["n_evaluated"] == n
    assert 0.0 <= report["overall_positive_prediction_rate"] <= 1.0
    worst = report["summary"]["worst_demographic_parity_difference"]
    per_attribute = [a["demographic_parity_difference"] for a in report["attributes"].values()]
    assert worst == pytest.approx(max(per_attribute))
    assert report["summary"]["attribute_with_largest_parity_gap"] in report["attributes"]
    assert "interpretation_note" in report


# ---------------------------------------------------------------------------
# Fairness-aware training
# ---------------------------------------------------------------------------


def test_penalty_is_zero_when_every_group_predicts_alike():
    probabilities = torch.full((16,), 0.4, requires_grad=True)
    groups = torch.tensor([[i % 2] for i in range(16)])
    penalty = batch_demographic_parity_penalty(probabilities, groups, min_group_count=4)
    assert penalty.item() == pytest.approx(0.0, abs=1e-6)


def test_penalty_grows_with_the_gap_between_groups():
    groups = torch.tensor([[0]] * 8 + [[1]] * 8)
    small = torch.cat([torch.full((8,), 0.45), torch.full((8,), 0.55)])
    large = torch.cat([torch.full((8,), 0.10), torch.full((8,), 0.90)])

    assert batch_demographic_parity_penalty(small, groups).item() == pytest.approx(0.10, abs=1e-5)
    assert batch_demographic_parity_penalty(large, groups).item() == pytest.approx(0.80, abs=1e-5)


def test_penalty_is_differentiable():
    probabilities = torch.rand(20, requires_grad=True)
    groups = torch.tensor([[i % 2, i % 3] for i in range(20)])

    penalty = batch_demographic_parity_penalty(probabilities, groups, min_group_count=4)
    penalty.backward()

    assert probabilities.grad is not None
    assert torch.isfinite(probabilities.grad).all()
    assert probabilities.grad.abs().sum() > 0


def test_underrepresented_groups_are_skipped_rather_than_trusted():
    """One student is not a group mean; including it would inject pure noise."""
    probabilities = torch.cat([torch.full((10,), 0.5), torch.tensor([0.99])])
    groups = torch.tensor([[0]] * 10 + [[1]])

    penalty = batch_demographic_parity_penalty(probabilities, groups, min_group_count=4)
    assert penalty.item() == pytest.approx(0.0, abs=1e-6)


def test_penalty_averages_across_attributes():
    # Attribute 0 has a 0.4 gap, attribute 1 has none -> mean penalty 0.2.
    probabilities = torch.tensor([0.3] * 8 + [0.7] * 8)
    groups = torch.tensor([[0, i % 2] for i in range(8)] + [[1, i % 2] for i in range(8)])

    penalty = batch_demographic_parity_penalty(probabilities, groups, min_group_count=4)
    assert penalty.item() == pytest.approx(0.2, abs=1e-5)


def test_penalty_requires_two_dimensional_group_codes():
    with pytest.raises(ValueError, match=r"\(B, K\)"):
        batch_demographic_parity_penalty(torch.rand(8), torch.zeros(8, dtype=torch.long))


def test_generated_fairness_report_is_well_formed(config):
    """The committed report must have real numbers in every documented slot."""
    import json

    from src.utils.config import abs_path

    path = abs_path(config.paths.fairness_dir) / "fairness_report.json"
    if not path.exists():
        pytest.skip("Fairness report not found. Run `make train` first.")

    report = json.loads(path.read_text(encoding="utf-8"))
    assert set(report["attributes"]) == set(config.fairness.sensitive_attributes)
    assert report["n_evaluated"] > 0

    for name, attribute in report["attributes"].items():
        assert attribute["groups"], f"{name} has no groups"
        for group in attribute["groups"].values():
            assert group["n"] >= 0
            assert 0.0 <= group["positive_prediction_rate"] <= 1.0
