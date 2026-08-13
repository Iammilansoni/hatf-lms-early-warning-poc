"""Shared look and feel.

Design intent: this is a *support* tool, so the visual language stays calm.
Risk bands are colour-coded but muted, "high risk" is never rendered as an alarm,
and the responsible-AI banner is present on every page rather than buried in a
help menu.
"""

from __future__ import annotations

import streamlit as st

RISK_COLORS: dict[str, str] = {
    "low": "#15803d",
    "medium": "#b45309",
    "high": "#b91c1c",
}

RISK_BACKGROUNDS: dict[str, str] = {
    "low": "#dcfce7",
    "medium": "#fef3c7",
    "high": "#fee2e2",
}

RISK_WORDING: dict[str, str] = {
    "low": "Engagement in line with the cohort",
    "medium": "Some early signs - worth a check-in",
    "high": "May benefit from proactive outreach",
}

RESPONSIBLE_AI_BANNER = (
    "**This system is a decision-support tool.** It does not replace human judgement. "
    "Risk flags indicate that a student may benefit from timely support and should be "
    "reviewed by an educator or advisor."
)

SYNTHETIC_NOTE = (
    "All data shown is synthetic and generated for demonstration. "
    "No real student records are used anywhere in this project."
)


def bootstrap_page(title: str, icon: str = "🎓") -> None:
    """Standard page configuration. Call once at the top of every page."""
    st.set_page_config(
        page_title=f"{title} - HATF Early Warning",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def responsible_ai_banner() -> None:
    """The banner that appears on every page."""
    st.info(RESPONSIBLE_AI_BANNER, icon="🤝")


def section(title: str, description: str | None = None) -> None:
    """A titled section with optional one-line explanation."""
    st.markdown(f"#### {title}")
    if description:
        st.caption(description)


def risk_pill(level: str, probability: float | None = None) -> str:
    """Inline HTML badge for a risk band."""
    label = level.capitalize()
    if probability is not None:
        label += f" · {probability:.0%}"
    return (
        f"<span style='background:{RISK_BACKGROUNDS[level]};color:{RISK_COLORS[level]};"
        f"padding:4px 12px;border-radius:999px;font-weight:600;font-size:0.9rem;'>"
        f"{label}</span>"
    )


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    """Render a row of ``(label, value, help)`` metric cards."""
    columns = st.columns(len(items))
    for column, (label, value, helptext) in zip(columns, items):
        column.metric(label, value, help=helptext)


def render_sidebar(source, active_week: int | None = None) -> None:
    """Sidebar shared by every page: provenance, mode and the synthetic-data note."""
    with st.sidebar:
        st.markdown("### HATF Early Warning")
        st.caption("Research-to-product POC · Milan Soni")

        health = source.health()
        st.markdown(
            f"**Profile:** `{health['profile']}`  \n"
            f"**Students:** {health['num_students']}  \n"
            f"**Weeks:** {health['num_weeks']}  \n"
            f"**Decision threshold:** {health['decision_threshold']:.2f}  \n"
            f"**MC dropout passes:** {health['mc_samples']}"
        )
        if active_week is not None:
            st.markdown(f"**Viewing week:** {active_week}")

        st.divider()
        icon = "🔌" if source.mode == "api" else "💻"
        st.caption(f"{icon} Data source: {source.mode_label}")
        if source.mode == "local":
            st.caption("Start the API (`make api`) to serve the dashboard over HTTP instead.")

        st.divider()
        st.caption(SYNTHETIC_NOTE)
