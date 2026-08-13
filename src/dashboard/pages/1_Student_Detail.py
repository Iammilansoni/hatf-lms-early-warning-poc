"""Student Detail - the explainability page.

Everything an advisor needs before deciding whether to reach out: the trajectory,
which weeks the model leaned on, which behaviours moved the score, how confident
the model is, and concrete next steps.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st  # noqa: E402

from src.dashboard.components.charts import attention_chart, indicator_chart, trajectory_chart  # noqa: E402
from src.dashboard.components.theme import (  # noqa: E402
    RISK_COLORS,
    bootstrap_page,
    metric_row,
    render_sidebar,
    responsible_ai_banner,
    risk_pill,
    section,
)
from src.dashboard.session import get_source, week_selector  # noqa: E402

bootstrap_page("Student Detail")
source = get_source()

st.title("Student Detail")
st.caption("Why the model reached this assessment, in units an educator can check.")
responsible_ai_banner()

# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

students = source.student_ids()
demo_ids = students.get("demo_student_ids", [])
all_ids = students.get("student_ids", [])
ordered_ids = demo_ids + [sid for sid in all_ids if sid not in demo_ids]

selector, week_column = st.columns([3, 2])
with selector:
    default_index = 0
    if "selected_student" in st.session_state and st.session_state["selected_student"] in ordered_ids:
        default_index = ordered_ids.index(st.session_state["selected_student"])
    student_id = st.selectbox(
        "Student",
        ordered_ids,
        index=default_index,
        help="Demo students are listed first - they are stable examples of each risk pattern.",
    )
    st.session_state["selected_student"] = student_id
with week_column:
    week = week_selector(source, key="student_week")

render_sidebar(source, active_week=week)

health = source.health()
trajectory = source.trajectory(student_id)
explanation = source.explanation(student_id, week)
context = trajectory.get("student_context", {})

# ---------------------------------------------------------------------------
# Headline
# ---------------------------------------------------------------------------

header_left, header_right = st.columns([3, 2])
with header_left:
    st.markdown(f"### {student_id}")
    st.markdown(
        risk_pill(explanation["risk_level"], explanation["risk_probability"]),
        unsafe_allow_html=True,
    )
with header_right:
    tags = " · ".join(
        str(context.get(key, "-"))
        for key in ("course_id", "gender", "age_group", "academic_background")
    )
    st.caption(f"**Context:** {tags}")
    archetype = source.archetypes().get(student_id)
    if archetype:
        st.caption(
            f"**Simulated behaviour pattern:** `{archetype}` "
            "(generator ground truth for the synthetic cohort - not a model input)"
        )

metric_row(
    [
        ("Risk score", f"{explanation['risk_probability']:.0%}", "MC-dropout mean over stochastic passes."),
        ("Confidence", f"{explanation['confidence_score']:.0%}", "1 - (uncertainty / 0.5), clipped to [0,1]."),
        (
            "Uncertainty",
            f"±{explanation['uncertainty_std']:.3f} ({explanation['uncertainty_level']})",
            "Standard deviation of the prediction across Monte Carlo Dropout passes.",
        ),
        (
            "Human review",
            "Recommended" if explanation["requires_human_review"] else "Not flagged",
            explanation.get("review_reason") or "Stochastic passes agree on this estimate.",
        ),
    ]
)

if explanation["requires_human_review"]:
    st.warning(
        f"**Advisor review recommended.** {explanation.get('review_reason', '').capitalize()}. "
        "Treat this as a prompt to look at the student's situation, not as a conclusion.",
        icon="🔍",
    )

st.divider()

# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------

section("What the model is seeing")
st.markdown(f"> {explanation['natural_language_explanation']}")

left, right = st.columns([3, 2])

with left:
    section(
        "Risk trajectory",
        f"One score per week, each using only weeks 1..t. Earliest supported week: {health['min_prediction_week']}.",
    )
    st.plotly_chart(
        trajectory_chart(
            weeks=trajectory["weeks"],
            probabilities=trajectory["risk_probabilities"],
            lower=[
                max(p - s, 0.0)
                for p, s in zip(trajectory["risk_probabilities"], trajectory["uncertainty_stds"])
            ],
            upper=[
                min(p + s, 1.0)
                for p, s in zip(trajectory["risk_probabilities"], trajectory["uncertainty_stds"])
            ],
            threshold=float(health["decision_threshold"]),
            medium_band=float(health["medium_band"]),
            high_band=float(health["high_band"]),
        ),
        use_container_width=True,
    )
    st.caption(
        "The shaded band is ±1 standard deviation across Monte Carlo Dropout passes - "
        "a wide band means the model is unsure, not that the risk is higher."
    )

with right:
    section(
        "Which weeks the model attends to",
        "Attention weights from the model's temporal attention layer.",
    )
    top_weeks = [int(item["week"]) for item in explanation["top_attention_weeks"]]
    concentrated = bool(explanation.get("attention_is_concentrated", True))
    st.plotly_chart(
        attention_chart(explanation["attention_weights"], top_weeks if concentrated else []),
        use_container_width=True,
    )
    if concentrated:
        st.caption(
            "Highlighted bars are the "
            + ", ".join(f"week {w}" for w in top_weeks)
            + " the assessment leans on most."
        )
    else:
        st.caption(
            f"Attention is effectively uniform here (spread {explanation.get('attention_spread', 0):.3f}). "
            "The model draws on the whole history evenly rather than singling out a week, so no week "
            "is highlighted - calling one 'most important' would be reading noise. See docs/LIMITATIONS.md."
        )

st.divider()

# ---------------------------------------------------------------------------
# Adaptive time windows
# ---------------------------------------------------------------------------

window_usage = explanation.get("temporal_window_usage") or []
if window_usage:
    section(
        "How far back the model looked",
        "HATF learns its own time windows rather than being given a fixed one. These are the "
        "weights it chose for this student - a volatile learner is read through a short window, "
        "a slow drifter through a long one.",
    )
    dominant = max(item["usage"] for item in window_usage)
    for column, item in zip(st.columns(len(window_usage)), window_usage):
        with column:
            st.metric(
                item["label"],
                f"{item['usage']:.0%}",
                help="Share of the adaptive-window gate, averaged over the observed weeks.",
            )
            st.progress(min(float(item["usage"]), 1.0))
            if item["usage"] == dominant:
                st.caption("Dominant scale for this student.")

    st.divider()

# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

section(
    "Behavioural signals behind this score",
    "Each bar shows how far the risk moves when that signal is replaced with the cohort average. "
    "It measures what the model is sensitive to - it is not a causal claim.",
)

chart_column, table_column = st.columns([3, 3])

with chart_column:
    st.plotly_chart(
        indicator_chart(
            explanation["top_behavioral_indicators"], explanation["protective_indicators"]
        ),
        use_container_width=True,
    )

with table_column:
    rows = []
    for item in explanation["top_behavioral_indicators"]:
        rows.append(
            {
                "Signal": item["label"],
                "Area": item["group"].capitalize(),
                "This student": item["observed_display"],
                "Cohort": item["cohort_display"],
                "Compared to cohort": item["comparison"],
                "Effect on risk": f"{item['impact_on_risk']:+.1%}",
            }
        )
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(f"Values averaged over {explanation['top_behavioral_indicators'][0]['window']}.")
    else:
        st.success("No signal is pushing this student's risk upward.", icon="✅")

    if explanation["protective_indicators"]:
        protective = explanation["protective_indicators"][0]
        st.markdown(
            f"**Strongest protective signal:** {protective['label']} "
            f"({protective['observed_display']} vs cohort {protective['cohort_display']})"
        )

st.divider()

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

action_column, note_column = st.columns([3, 2])

with action_column:
    section("Suggested next steps", "Supportive actions an advisor can take this week.")
    for action in explanation["recommended_actions"]:
        st.markdown(f"- {action}")

with note_column:
    section("Before you act")
    st.markdown(
        f"<div style='border-left:4px solid {RISK_COLORS['medium']};padding:0.6rem 0.9rem;"
        f"background:#f8fafc;border-radius:4px;'>{explanation['responsible_ai_note']}</div>",
        unsafe_allow_html=True,
    )
    st.caption(explanation["method_note"])

with st.expander("Raw explanation payload (what `GET /students/{id}/explanation` returns)"):
    st.json(explanation)
