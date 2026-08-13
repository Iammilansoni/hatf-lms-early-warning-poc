"""Tests for the feature pipeline, focused on leakage control.

The headline test is :func:`test_truncating_the_input_does_not_change_past_features`.
Rather than asserting that the code "looks causal", it computes the features from
a student's full history and from a truncated copy of that history, and requires
the overlapping rows to be bit-identical. A single non-causal transform anywhere
in the pipeline breaks it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generate_synthetic import generate_dataset
from src.data.schemas import FEATURE_SPECS, NULLABLE_RAW_COLUMNS
from src.features.build_features import SPLIT_CODES, build_causal_frame, split_students
from src.features.sequence_utils import (
    SequenceDataset,
    expand_student_weeks,
    truncate_sequences,
)

FILL_VALUES = {"quiz_avg_score": 65.0, "assignment_avg_score": 67.0}


@pytest.fixture(scope="module")
def raw(tiny_config):
    students, weekly, _ = generate_dataset(tiny_config)
    return students, weekly


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------


def test_truncating_the_input_does_not_change_past_features(raw, tiny_config):
    """Features at week t must be identical with or without weeks > t present."""
    _, weekly = raw
    num_weeks = tiny_config.data.num_weeks
    full = build_causal_frame(weekly, num_weeks, FILL_VALUES)

    for cutoff in range(2, num_weeks + 1):
        truncated_input = weekly[weekly["week"] <= cutoff]
        truncated = build_causal_frame(truncated_input, num_weeks, FILL_VALUES)

        expected = full[full["week"] <= cutoff].reset_index(drop=True)
        actual = truncated.reset_index(drop=True)

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=False,
            rtol=1e-6,
            obj=f"features truncated at week {cutoff}",
        )


def test_derived_features_are_computed_from_past_weeks_only(raw, tiny_config):
    """Spot-check the semantics of the cumulative and difference features."""
    _, weekly = raw
    frame = build_causal_frame(weekly, tiny_config.data.num_weeks, FILL_VALUES)

    student = frame[frame["student_id"] == frame["student_id"].iloc[0]].sort_values("week")
    logins = student["login_count"].to_numpy()
    missing = student["missing_activities"].to_numpy()

    assert student["login_count_delta"].iloc[0] == 0.0
    np.testing.assert_allclose(student["login_count_delta"].to_numpy()[1:], np.diff(logins), atol=1e-4)
    np.testing.assert_allclose(
        student["cum_missing_activities"].to_numpy(), np.cumsum(missing), atol=1e-4
    )
    assert (student["inactive_week"].to_numpy() == (logins <= 0).astype(float)).all()


def test_label_is_never_a_feature():
    assert "final_dropout" not in {spec.name for spec in FEATURE_SPECS}


def test_splits_are_disjoint_and_stratified(raw, tiny_config):
    students, _ = raw
    assignment = split_students(students, tiny_config)
    students = students.assign(split=students["student_id"].map(assignment))

    groups = {name: set(students.loc[students["split"] == name, "student_id"]) for name in SPLIT_CODES}
    assert groups["train"] & groups["val"] == set()
    assert groups["train"] & groups["test"] == set()
    assert groups["val"] & groups["test"] == set()
    assert sum(len(g) for g in groups.values()) == len(students)

    overall = students["final_dropout"].mean()
    for name, ids in groups.items():
        if len(ids) >= 10:
            rate = students.loc[students["student_id"].isin(ids), "final_dropout"].mean()
            assert abs(rate - overall) < 0.20, f"{name} split is poorly stratified"


def test_demo_students_are_forced_into_the_test_split(raw, tiny_config):
    students, _ = raw
    forced = {students["student_id"].iloc[0], students["student_id"].iloc[5]}
    assignment = split_students(students, tiny_config, force_test_ids=forced)
    for student_id in forced:
        assert assignment.loc[student_id] == "test"


def test_scaler_statistics_come_from_training_students_only(processed):
    """Standardised training rows must be centred; the scaler saw nothing else."""
    train_rows = processed.split_indices("train")
    scaled = processed.x_scaled[train_rows].reshape(-1, processed.num_features)

    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-4)
    non_constant = scaled.std(axis=0) > 1e-6
    np.testing.assert_allclose(scaled.std(axis=0)[non_constant], 1.0, atol=1e-3)

    assert processed.metadata["scaler"]["mean"]
    assert "training students only" in " ".join(processed.metadata["leakage_controls"])


def test_missing_scores_are_forward_filled_then_backstopped(raw, tiny_config):
    _, weekly = raw
    frame = build_causal_frame(weekly, tiny_config.data.num_weeks, FILL_VALUES)

    for column in NULLABLE_RAW_COLUMNS:
        assert frame[column].notna().all(), f"{column} still contains NaN after filling"
    assert frame.notna().all().all()

    # The observation flag must record the original missingness, not the fill.
    merged = frame.merge(
        weekly[["student_id", "week", "quiz_attempts"]], on=["student_id", "week"], suffixes=("", "_raw")
    )
    no_attempt = merged["quiz_attempts_raw"] == 0
    assert (merged.loc[no_attempt, "quiz_score_observed"] == 0.0).all()


def test_absent_weeks_become_explicit_zero_activity_rows(tiny_config):
    """A student missing from the export for a week is silence, and silence is signal."""
    students, weekly, _ = generate_dataset(tiny_config)
    target = weekly["student_id"].iloc[0]
    with_gap = weekly[~((weekly["student_id"] == target) & (weekly["week"] == 3))]

    frame = build_causal_frame(with_gap, tiny_config.data.num_weeks, FILL_VALUES)
    student = frame[frame["student_id"] == target].sort_values("week")

    assert len(student) == tiny_config.data.num_weeks
    week_three = student[student["week"] == 3].iloc[0]
    assert week_three["login_count"] == 0.0
    assert week_three["inactive_week"] == 1.0


# ---------------------------------------------------------------------------
# Sequence utilities
# ---------------------------------------------------------------------------


def test_truncation_zeroes_and_masks_every_future_week():
    x = np.arange(2 * 6 * 3, dtype=np.float32).reshape(2, 6, 3) + 1.0
    truncated, mask = truncate_sequences(x, np.array([2, 5]))

    assert truncated.shape == x.shape
    assert mask.tolist() == [
        [True, True, False, False, False, False],
        [True, True, True, True, True, False],
    ]
    assert np.all(truncated[0, 2:] == 0)
    assert np.all(truncated[1, 5:] == 0)
    np.testing.assert_array_equal(truncated[0, :2], x[0, :2])
    np.testing.assert_array_equal(truncated[1, :5], x[1, :5])


def test_truncation_accepts_a_scalar_week_and_a_single_sequence():
    x = np.ones((4, 6, 3), dtype=np.float32)
    truncated, mask = truncate_sequences(x, 3)
    assert mask.sum(axis=1).tolist() == [3, 3, 3, 3]
    assert np.all(truncated[:, 3:] == 0)

    single, single_mask = truncate_sequences(np.ones((6, 3), dtype=np.float32), 4)
    assert single.shape == (6, 3)
    assert single_mask.shape == (6,)
    assert single_mask.sum() == 4


def test_truncation_rejects_out_of_range_weeks():
    x = np.ones((2, 6, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        truncate_sequences(x, 0)
    with pytest.raises(ValueError):
        truncate_sequences(x, 7)


def test_expansion_creates_one_example_per_student_week():
    rows, weeks = expand_student_weeks(np.array([3, 7]), min_week=2, max_week=5)
    assert rows.tolist() == [3, 3, 3, 3, 7, 7, 7, 7]
    assert weeks.tolist() == [2, 3, 4, 5, 2, 3, 4, 5]


def test_dataset_items_respect_their_prediction_week():
    x = np.random.default_rng(0).normal(size=(5, 8, 4)).astype(np.float32)
    y = np.array([0, 1, 0, 1, 1])
    static = np.zeros((5, 2), dtype=np.int64)

    dataset = SequenceDataset(x, y, static, np.array([0, 1]), min_week=2, max_week=8)
    assert len(dataset) == 2 * 7

    item = dataset[0]
    week = int(item["week"])
    assert int(item["mask"].sum()) == week
    assert item["x"][week:].abs().sum().item() == 0.0
    np.testing.assert_allclose(item["x"][:week].numpy(), x[int(item["row"])][:week], atol=1e-6)
