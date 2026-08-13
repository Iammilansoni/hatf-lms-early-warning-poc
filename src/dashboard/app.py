"""Cohort Overview - the dashboard's home page.

Answers the question an instructor actually opens this for: *who in my cohort
might need support this week, and how sure are we?*
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit executes this file directly, so the project root has to be importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src.dashboard.components.charts import risk_distribution_chart  # noqa: E402
from src.dashboard.components.theme import (  # noqa: E402
    RISK_WORDING,
    bootstrap_page,
    metric_row,
    render_sidebar,
    responsible_ai_banner,
    section,
)
from src.dashboard.session import get_source, week_selector  # noqa: E402

bootstrap_page("Cohort Overview")
source = get_source()

st.title("Cohort Overview")
st.caption(
    "Early-warning decision support built on the HATF architecture from the accepted paper "
    "*Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning "
    "Management Systems*. Synthetic data - demonstration only."
)
responsible_ai_banner()

week = week_selector(source, key="cohort_week")
render_sidebar(source, active_week=week)

summary = source.cohort_summary(week)
cohort = source.cohort(week)

# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------

metric_row(
    [
        ("Students", f"{summary['total_students']:,}", "Everyone enrolled in the simulated cohort."),
        ("Average risk score", f"{summary['average_risk']:.0%}", "Mean predicted dropout risk this week."),
        (
            "May benefit from outreach",
            f"{summary['high_risk_count']:,}",
            "Students in the high-risk band. This is a prompt to look, not a verdict.",
        ),
        (
            "Worth a check-in",
            f"{summary['medium_risk_count']:,}",
            "Students showing some early signs.",
        ),
        (
            "Flagged for human review",
            f"{summary['review_count']:,}",
            "Predictions the model is not confident about, or that sit near the decision threshold.",
        ),
    ]
)

st.divider()

# ---------------------------------------------------------------------------
# Distribution and composition
# ---------------------------------------------------------------------------

left, right = st.columns([3, 2])

with left:
    section(
        f"Risk distribution at week {week}",
        "Each student's score uses only the weeks up to and including this one.",
    )
    st.plotly_chart(
        risk_distribution_chart(cohort["risk_probability"], summary["decision_threshold"]),
        use_container_width=True,
    )

with right:
    section("Risk bands", "Bands are a presentation aid, not a decision rule.")
    for level in ("high", "medium", "low"):
        count = int(summary[f"{level}_risk_count"])
        share = count / max(summary["total_students"], 1)
        st.markdown(f"**{level.capitalize()} · {count:,} students ({share:.0%})**")
        st.caption(RISK_WORDING[level])
        st.progress(min(share, 1.0))

st.divider()

# ---------------------------------------------------------------------------
# Student list
# ---------------------------------------------------------------------------

section(
    "Students who may benefit from support",
    "Sorted by risk score. Open the **Student Detail** page for the reasoning behind any row.",
)

filters = st.columns([2, 2, 2, 2])
with filters[0]:
    levels = st.multiselect("Risk band", ["high", "medium", "low"], default=["high", "medium"])
with filters[1]:
    courses = sorted(cohort["course_id"].dropna().unique().tolist())
    course_filter = st.multiselect("Course", courses, default=[])
with filters[2]:
    demographic = st.selectbox(
        "Group by",
        ["(none)", "gender", "age_group", "academic_background"],
        help="Group breakdowns support fairness review. See the Fairness page for formal metrics.",
    )
with filters[3]:
    review_only = st.checkbox("Only predictions needing human review", value=False)

filtered = cohort[cohort["risk_level"].isin(levels)] if levels else cohort
if course_filter:
    filtered = filtered[filtered["course_id"].isin(course_filter)]
if review_only:
    filtered = filtered[filtered["requires_human_review"]]

if demographic != "(none)":
    breakdown = (
        filtered.groupby(demographic)
        .agg(students=("student_id", "count"), average_risk=("risk_probability", "mean"))
        .reset_index()
        .sort_values("average_risk", ascending=False)
    )
    st.dataframe(
        breakdown,
        use_container_width=True,
        hide_index=True,
        column_config={
            "average_risk": st.column_config.NumberColumn("Average risk", format="%.1f%%"),
        },
    )
    st.caption(
        "Group differences here reflect both model behaviour and genuine differences in the "
        "simulated cohort. Use the Fairness page to separate the two."
    )

table = filtered[
    [
        "student_id",
        "risk_probability",
        "risk_level",
        "confidence_score",
        "uncertainty_std",
        "requires_human_review",
        "course_id",
        "split",
    ]
].head(200)

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "student_id": st.column_config.TextColumn("Student"),
        "risk_probability": st.column_config.ProgressColumn(
            "Risk score", format="%.0f%%", min_value=0.0, max_value=1.0
        ),
        "risk_level": st.column_config.TextColumn("Band"),
        "confidence_score": st.column_config.NumberColumn("Confidence", format="%.0f%%"),
        "uncertainty_std": st.column_config.NumberColumn("Uncertainty (±)", format="%.3f"),
        "requires_human_review": st.column_config.CheckboxColumn("Needs review"),
        "course_id": st.column_config.TextColumn("Course"),
        "split": st.column_config.TextColumn("Data split"),
    },
)
st.caption(
    f"Showing {min(len(filtered), 200):,} of {len(filtered):,} matching students. "
    "`split` shows whether the student was seen during training - the demo students are all held out."
)

demo_ids = source.student_ids().get("demo_student_ids", [])
if demo_ids:
    st.info(
        "**Demo shortcut:** open the *Student Detail* page and pick "
        + ", ".join(f"`{sid}`" for sid in demo_ids[:3])
        + " to walk through a high, medium and low risk case.",
        icon="🧭",
    )
