"""Tests for synthetic data generation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.generate_synthetic import (
    ARCHETYPE_WEIGHTS,
    DEMO_BAND_SPECS,
    build_curves,
    generate_dataset,
    select_demo_students,
    simulate_weekly,
    summarise_behaviour,
)
from src.data.schemas import (
    ACADEMIC_BACKGROUNDS,
    AGE_GROUPS,
    ARCHETYPES,
    GENDERS,
    STUDENT_COLUMNS,
    WEEKLY_COLUMNS,
    WeeklyEngagementRecord,
    validate_students_frame,
    validate_weekly_frame,
)


@pytest.fixture(scope="module")
def dataset(tiny_config):
    return generate_dataset(tiny_config)


def test_tables_have_the_expected_shape(dataset, tiny_config):
    students, weekly, _ = dataset

    assert list(students.columns) == list(STUDENT_COLUMNS)
    assert list(weekly.columns) == list(WEEKLY_COLUMNS)
    assert len(students) == tiny_config.data.num_students
    assert len(weekly) == tiny_config.data.num_students * tiny_config.data.num_weeks
    assert weekly["week"].min() == 1
    assert weekly["week"].max() == tiny_config.data.num_weeks


def test_frames_pass_their_own_validators(dataset, tiny_config):
    students, weekly, _ = dataset
    validate_students_frame(students)
    validate_weekly_frame(weekly, num_weeks=tiny_config.data.num_weeks)


def test_every_student_has_every_week(dataset, tiny_config):
    _, weekly, _ = dataset
    counts = weekly.groupby("student_id").size()
    assert (counts == tiny_config.data.num_weeks).all()


def test_generation_is_deterministic(tiny_config):
    first_students, first_weekly, first_meta = generate_dataset(tiny_config)
    second_students, second_weekly, second_meta = generate_dataset(tiny_config)

    pd.testing.assert_frame_equal(first_students, second_students)
    pd.testing.assert_frame_equal(first_weekly, second_weekly)
    assert first_meta["demo_student_ids"] == second_meta["demo_student_ids"]


def test_no_personal_data_in_identifiers(dataset):
    """Identifiers must be synthetic tokens, never anything name-like."""
    students, _, _ = dataset
    assert students["student_id"].str.match(r"^(STU_\d{5}|student_(high|medium|low)_risk_\d{3})$").all()
    assert not {"name", "email", "address", "dob"} & set(students.columns)


def test_generated_artifacts_are_strictly_valid_json(config):
    """Python writes bare `NaN` by default, which is not valid JSON.

    Undefined rates are legitimate here (a group with no negative cases has no
    false-positive rate), so they must reach disk as `null` — otherwise every
    strict parser, including the dashboard's, rejects the file outright.
    """
    from src.utils.config import abs_path

    artifacts = abs_path(config.paths.artifacts_dir)
    if not artifacts.exists():
        pytest.skip("No artifacts yet. Run `make pipeline` first.")

    files = sorted(artifacts.rglob("*.json"))
    if not files:
        pytest.skip("No JSON artifacts found.")

    for path in files:
        text = path.read_text(encoding="utf-8")
        # `json.loads` accepts NaN by default; parse_constant is what rejects it,
        # matching the strictness of JavaScript, jq and every other JSON reader.
        json.loads(
            text,
            parse_constant=lambda token: pytest.fail(
                f"{path.name} contains the non-JSON literal '{token}' — "
                "write it through src.utils.json_io instead"
            ),
        )


def test_json_writer_converts_non_finite_values_to_null():
    from src.utils.json_io import dumps, sanitise

    payload = {
        "ok": 1.5,
        "undefined_rate": float("nan"),
        "unbounded": float("inf"),
        "nested": [{"also_nan": float("-inf")}],
    }
    cleaned = sanitise(payload)
    assert cleaned["undefined_rate"] is None
    assert cleaned["unbounded"] is None
    assert cleaned["nested"][0]["also_nan"] is None
    assert cleaned["ok"] == 1.5

    # Round-trips through a strict parse.
    reparsed = json.loads(dumps(payload), parse_constant=lambda t: pytest.fail(t))
    assert reparsed["undefined_rate"] is None


def test_all_four_paper_feature_families_are_present():
    """The paper defines four families; temporal is not folded into activity."""
    from src.data.schemas import FEATURE_SPECS

    groups = {spec.group for spec in FEATURE_SPECS}
    assert groups == {"activity", "assessment", "interaction", "temporal"}

    temporal = {spec.name for spec in FEATURE_SPECS if spec.group == "temporal"}
    # time-of-day activity, day-of-week patterns, and session regularity
    assert "time_of_day_entropy" in temporal
    assert "weekend_activity_ratio" in temporal
    assert "day_regularity" in temporal


def test_sensitive_attributes_use_the_declared_vocabularies(dataset):
    students, _, _ = dataset
    assert set(students["gender"]) <= set(GENDERS)
    assert set(students["age_group"]) <= set(AGE_GROUPS)
    assert set(students["academic_background"]) <= set(ACADEMIC_BACKGROUNDS)


def test_dropout_rate_lands_near_the_configured_target(dataset, tiny_config):
    students, _, _ = dataset
    observed = students["final_dropout"].mean()
    # Sampling noise on 60 students is large; the check is that the solver aimed
    # at the right place, not that it hit it exactly.
    assert abs(observed - tiny_config.data.dropout_target_rate) < 0.15


def test_problem_is_not_trivially_separable(config):
    """A perfectly separable task would make every downstream metric meaningless."""
    students, weekly, metadata = generate_dataset(config)
    merged = weekly.groupby("student_id")["login_count"].mean().rename("mean_login")
    joined = students.join(merged, on="student_id")

    dropout_logins = joined.loc[joined["final_dropout"] == 1, "mean_login"]
    retained_logins = joined.loc[joined["final_dropout"] == 0, "mean_login"]

    # The groups must differ (there is signal)...
    assert dropout_logins.mean() < retained_logins.mean()
    # ...but overlap substantially (the task is not trivial).
    overlap = (dropout_logins > retained_logins.quantile(0.25)).mean()
    assert overlap > 0.15, "dropout students are too cleanly separated from retained ones"
    assert 0.0 < metadata["observed_dropout_rate"] < 1.0


def test_all_archetypes_are_weighted_and_produce_valid_curves(tiny_config, rng):
    assert set(ARCHETYPE_WEIGHTS) == set(ARCHETYPES)

    for archetype in ARCHETYPES:
        activity, assessment, social = build_curves(archetype, 12, rng)
        assert activity.shape == assessment.shape == social.shape == (12,)
        assert np.isfinite(activity).all()
        assert (activity >= 0).all() and (assessment >= 0).all() and (social >= 0).all()


def test_disengagement_archetypes_actually_decline(rng):
    """The archetype names have to mean something."""
    for archetype in ("gradual_disengagement", "sudden_disengagement"):
        declines = []
        for _ in range(20):
            activity, _, _ = build_curves(archetype, 12, rng)
            declines.append(activity[-4:].mean() < activity[:4].mean())
        assert sum(declines) >= 18, f"{archetype} should decline in nearly every draw"

    stable = []
    for _ in range(20):
        activity, _, _ = build_curves("consistently_engaged", 12, rng)
        stable.append(abs(activity[-4:].mean() - activity[:4].mean()) < 0.35)
    assert sum(stable) >= 18


def test_weekly_rows_satisfy_the_record_schema(dataset):
    _, weekly, _ = dataset
    for record in weekly.head(50).to_dict(orient="records"):
        cleaned = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        WeeklyEngagementRecord(**cleaned)


def test_scores_are_missing_exactly_when_nothing_was_attempted(dataset):
    _, weekly, _ = dataset
    no_quiz = weekly["quiz_attempts"] == 0
    assert weekly.loc[no_quiz, "quiz_avg_score"].isna().all()
    assert weekly.loc[~no_quiz, "quiz_avg_score"].notna().all()

    no_submission = weekly["assignment_submissions"] == 0
    assert weekly.loc[no_submission, "assignment_avg_score"].isna().all()


def test_demo_students_are_selected_into_their_bands(config):
    """The named demo students must actually sit where their names claim."""
    students, _, metadata = generate_dataset(config)
    demo_ids = metadata["demo_student_ids"]
    assert len(demo_ids) == 3 * config.data.demo_students_per_band

    propensity = metadata["latent_propensity"]
    for band, spec in DEMO_BAND_SPECS.items():
        low, high = spec["bounds"]
        band_ids = [sid for sid in demo_ids if sid.startswith(f"student_{band}_risk")]
        assert band_ids, f"no demo students selected for the {band} band"
        for sid in band_ids:
            assert low <= propensity[sid] < high, f"{sid} outside the {band} band"

    # High-risk demo students dropped out; low-risk ones did not.
    labels = students.set_index("student_id")["final_dropout"]
    assert labels[[s for s in demo_ids if "high" in s]].eq(1).all()
    assert labels[[s for s in demo_ids if "low" in s]].eq(0).all()


def test_demo_selection_handles_an_empty_band_gracefully():
    """A pathological cohort must fall back rather than crash the whole run."""
    from src.data.generate_synthetic import StudentProfile

    profiles = [
        StudentProfile(
            student_id=f"STU_{i:05d}",
            course_id="COURSE_01",
            gender="female",
            age_group="18_to_21",
            academic_background="stem",
            archetype="consistently_engaged",
            ability=0.5,
            activity_level=1.0,
            social_level=1.0,
            regularity_base=0.5,
            entropy_base=0.4,
        )
        for i in range(9)
    ]
    # Every student has identical mid-range risk, so no band's filter matches.
    propensities = np.full(9, 0.5)
    labels = np.zeros(9, dtype=int)
    signals = {"early": np.zeros(9), "mid": np.zeros(9), "full": np.zeros(9)}

    renames = select_demo_students(profiles, labels, propensities, signals, per_band=3)
    assert len(renames) == 9
    assert len(set(renames.values())) == 9


def test_behaviour_summary_windows_only_see_their_own_weeks(tiny_config, rng):
    """The early window must be computable from the first two weeks alone."""
    from src.data.generate_synthetic import StudentProfile

    profile = StudentProfile(
        student_id="STU_00001",
        course_id="COURSE_01",
        gender="male",
        age_group="22_to_25",
        academic_background="stem",
        archetype="gradual_disengagement",
        ability=0.6,
        activity_level=1.0,
        social_level=1.0,
        regularity_base=0.6,
        entropy_base=0.4,
    )
    weekly = simulate_weekly(profile, 8, rng)

    full = summarise_behaviour(weekly)
    truncated = summarise_behaviour(weekly.iloc[:2])

    for key in (k for k in full if k.startswith("early_")):
        assert full[key] == pytest.approx(truncated[key], nan_ok=True)
