"""Domain schema for the synthetic LMS dataset.

This module is the single source of truth for:

* the raw table columns (``students.csv`` / ``weekly_engagement.csv``),
* the model feature vocabulary (raw weekly signals + causal derived features),
* how each feature should be *described to an educator* and whether a higher
  value is protective or concerning.

The explanation layer, the dashboard and ``docs/DATA_DICTIONARY.md`` all read
from here, so a feature can never drift out of sync with its description.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Categorical vocabularies
# ---------------------------------------------------------------------------

GENDERS: tuple[str, ...] = ("female", "male", "nonbinary", "prefer_not_to_say")
AGE_GROUPS: tuple[str, ...] = ("18_to_21", "22_to_25", "26_to_30", "over_30")
ACADEMIC_BACKGROUNDS: tuple[str, ...] = ("stem", "business", "humanities", "other")
SENSITIVE_ATTRIBUTES: tuple[str, ...] = ("gender", "age_group", "academic_background")

#: Behavioural archetypes used by the generator. The label is *not* set directly
#: from the archetype - it is sampled from a latent propensity computed from the
#: generated behaviour itself (see ``generate_synthetic.py``).
ARCHETYPES: tuple[str, ...] = (
    "consistently_engaged",
    "gradual_disengagement",
    "sudden_disengagement",
    "early_struggle_recovery",
    "low_activity_steady",
    "assessment_driven_risk",
    "interaction_driven_risk",
)

STUDENT_COLUMNS: tuple[str, ...] = (
    "student_id",
    "course_id",
    "gender",
    "age_group",
    "academic_background",
    "final_dropout",
)

#: The paper's four feature families. `temporal` is kept separate from `activity`
#: on purpose: "how much a student does" and "when they do it" are different
#: signals, and a student whose routine collapses into weekend cramming can look
#: perfectly healthy on activity volume alone.
FeatureGroup = Literal["activity", "assessment", "interaction", "temporal"]


# ---------------------------------------------------------------------------
# Feature specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    """Description of one model input feature.

    Attributes:
        name: Column name in the engineered feature table.
        group: Paper-aligned feature family (activity / assessment / interaction).
        label: Educator-facing description used in explanations and charts.
        unit: Short unit string for display ("per week", "%", "0-1 score").
        risk_direction: ``+1`` if a *higher* value indicates more concern,
            ``-1`` if a higher value is protective. Used to phrase indicators.
        derived: True when the feature is computed by the feature pipeline from
            past weeks only, rather than read directly from the raw logs.
    """

    name: str
    group: FeatureGroup
    label: str
    unit: str
    risk_direction: int
    derived: bool = False


#: Raw weekly signals, grouped exactly as in the paper's feature taxonomy.
RAW_WEEKLY_FEATURES: tuple[FeatureSpec, ...] = (
    # --- Activity -----------------------------------------------------------
    FeatureSpec("login_count", "activity", "Logins", "per week", -1),
    FeatureSpec("session_minutes", "activity", "Time on platform", "minutes/week", -1),
    FeatureSpec("content_views", "activity", "Course material views", "per week", -1),
    # --- Temporal (when the work happens, not how much of it) ---------------
    FeatureSpec(
        "time_of_day_entropy", "temporal", "Irregularity of study times", "0-1 score", +1
    ),
    FeatureSpec("day_regularity", "temporal", "Study-day consistency", "0-1 score", -1),
    FeatureSpec(
        "weekend_activity_ratio", "temporal", "Share of study at weekends", "0-1 score", +1
    ),
    # --- Assessment ---------------------------------------------------------
    FeatureSpec("quiz_attempts", "assessment", "Quiz attempts", "per week", -1),
    FeatureSpec("quiz_avg_score", "assessment", "Average quiz score", "%", -1),
    FeatureSpec("assignment_submissions", "assessment", "Assignments submitted", "per week", -1),
    FeatureSpec("assignment_avg_score", "assessment", "Average assignment score", "%", -1),
    FeatureSpec("late_submissions", "assessment", "Late submissions", "per week", +1),
    FeatureSpec("missing_activities", "assessment", "Missed activities", "per week", +1),
    # --- Interaction --------------------------------------------------------
    FeatureSpec("forum_posts", "interaction", "Discussion posts", "per week", -1),
    FeatureSpec("forum_replies", "interaction", "Discussion replies", "per week", -1),
    FeatureSpec("peer_help_requests", "interaction", "Peer help requests", "per week", -1),
)

#: Derived features. Every one of these is computed using week ``<= t`` only
#: (week-over-week differences, cumulative sums, observation flags), which is
#: what makes truncating a sequence at week ``t`` a leakage-free operation.
DERIVED_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("login_count_delta", "activity", "Change in logins vs last week", "per week", -1, True),
    FeatureSpec(
        "session_minutes_delta", "activity", "Change in time on platform", "minutes/week", -1, True
    ),
    FeatureSpec(
        "content_views_delta", "activity", "Change in material views", "per week", -1, True
    ),
    FeatureSpec("inactive_week", "activity", "Weeks with no logins", "0/1 flag", +1, True),
    FeatureSpec(
        "day_regularity_delta", "temporal", "Change in study-day consistency", "0-1 score", -1, True
    ),
    FeatureSpec(
        "quiz_avg_score_delta", "assessment", "Change in quiz score", "percentage points", -1, True
    ),
    FeatureSpec(
        "cum_missing_activities", "assessment", "Missed activities so far", "cumulative", +1, True
    ),
    FeatureSpec(
        "cum_late_submissions", "assessment", "Late submissions so far", "cumulative", +1, True
    ),
    FeatureSpec(
        "quiz_score_observed", "assessment", "Weeks with a graded quiz", "0/1 flag", -1, True
    ),
    FeatureSpec(
        "assignment_score_observed",
        "assessment",
        "Weeks with a graded assignment",
        "0/1 flag",
        -1,
        True,
    ),
)

FEATURE_SPECS: tuple[FeatureSpec, ...] = RAW_WEEKLY_FEATURES + DERIVED_FEATURES

#: Columns written to ``weekly_engagement.csv``.
WEEKLY_COLUMNS: tuple[str, ...] = ("student_id", "week") + tuple(
    spec.name for spec in RAW_WEEKLY_FEATURES
)

#: Raw score columns that are legitimately missing when nothing was submitted.
NULLABLE_RAW_COLUMNS: tuple[str, ...] = ("quiz_avg_score", "assignment_avg_score")


def feature_names(include_derived: bool = True) -> list[str]:
    """Return the ordered model feature names."""
    specs = FEATURE_SPECS if include_derived else RAW_WEEKLY_FEATURES
    return [spec.name for spec in specs]


def spec_by_name(name: str) -> FeatureSpec:
    """Look up a :class:`FeatureSpec` by column name."""
    for spec in FEATURE_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Unknown feature '{name}'")


# ---------------------------------------------------------------------------
# Row-level pydantic models (used by tests and by the API's raw-sequence input)
# ---------------------------------------------------------------------------


class StudentRecord(BaseModel):
    """One row of ``students.csv``."""

    student_id: str
    course_id: str
    gender: str
    age_group: str
    academic_background: str
    final_dropout: int = Field(ge=0, le=1)


class WeeklyEngagementRecord(BaseModel):
    """One row of ``weekly_engagement.csv``."""

    student_id: str
    week: int = Field(ge=1)
    login_count: float = Field(ge=0)
    session_minutes: float = Field(ge=0)
    content_views: float = Field(ge=0)
    quiz_attempts: float = Field(ge=0)
    quiz_avg_score: float | None = Field(default=None, ge=0, le=100)
    assignment_submissions: float = Field(ge=0)
    assignment_avg_score: float | None = Field(default=None, ge=0, le=100)
    forum_posts: float = Field(ge=0)
    forum_replies: float = Field(ge=0)
    peer_help_requests: float = Field(ge=0)
    late_submissions: float = Field(ge=0)
    missing_activities: float = Field(ge=0)
    time_of_day_entropy: float = Field(ge=0, le=1)
    day_regularity: float = Field(ge=0, le=1)
    weekend_activity_ratio: float = Field(ge=0, le=1)


# ---------------------------------------------------------------------------
# Frame-level validation
# ---------------------------------------------------------------------------


def validate_students_frame(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the students table is malformed."""
    missing = [c for c in STUDENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"students frame is missing columns: {missing}")
    if df["student_id"].duplicated().any():
        raise ValueError("students frame contains duplicate student_id values")
    if not df["final_dropout"].isin([0, 1]).all():
        raise ValueError("final_dropout must be binary (0/1)")
    for column, allowed in (
        ("gender", GENDERS),
        ("age_group", AGE_GROUPS),
        ("academic_background", ACADEMIC_BACKGROUNDS),
    ):
        unexpected = set(df[column].unique()) - set(allowed)
        if unexpected:
            raise ValueError(f"unexpected values in '{column}': {sorted(unexpected)}")


def validate_weekly_frame(df: pd.DataFrame, num_weeks: int | None = None) -> None:
    """Raise ``ValueError`` if the weekly engagement table is malformed."""
    missing = [c for c in WEEKLY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"weekly frame is missing columns: {missing}")
    if df.duplicated(subset=["student_id", "week"]).any():
        raise ValueError("weekly frame contains duplicate (student_id, week) rows")
    if (df["week"] < 1).any():
        raise ValueError("weeks must start at 1")
    if num_weeks is not None and int(df["week"].max()) != num_weeks:
        raise ValueError(f"expected max week == {num_weeks}, found {int(df['week'].max())}")

    numeric = [c for c in WEEKLY_COLUMNS if c not in ("student_id", "week")]
    negative = [c for c in numeric if (df[c].fillna(0) < 0).any()]
    if negative:
        raise ValueError(f"negative values found in: {negative}")

    for bounded in ("time_of_day_entropy", "day_regularity", "weekend_activity_ratio"):
        if not df[bounded].between(0.0, 1.0).all():
            raise ValueError(f"'{bounded}' must lie in [0, 1]")
