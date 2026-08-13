"""Synthetic LMS data generation and the domain schema it conforms to."""

from src.data.schemas import (
    ACADEMIC_BACKGROUNDS,
    AGE_GROUPS,
    ARCHETYPES,
    DERIVED_FEATURES,
    FEATURE_SPECS,
    GENDERS,
    RAW_WEEKLY_FEATURES,
    SENSITIVE_ATTRIBUTES,
    STUDENT_COLUMNS,
    WEEKLY_COLUMNS,
    FeatureSpec,
    feature_names,
    validate_students_frame,
    validate_weekly_frame,
)

__all__ = [
    "ACADEMIC_BACKGROUNDS",
    "AGE_GROUPS",
    "ARCHETYPES",
    "DERIVED_FEATURES",
    "FEATURE_SPECS",
    "GENDERS",
    "RAW_WEEKLY_FEATURES",
    "SENSITIVE_ATTRIBUTES",
    "STUDENT_COLUMNS",
    "WEEKLY_COLUMNS",
    "FeatureSpec",
    "feature_names",
    "validate_students_frame",
    "validate_weekly_frame",
]
