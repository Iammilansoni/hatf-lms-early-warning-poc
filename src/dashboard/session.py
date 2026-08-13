"""Cached, process-wide access to the data source.

``st.cache_resource`` keeps one :class:`~src.dashboard.data_source.DataSource`
alive across reruns and across pages, so the model is loaded (or the API probed)
exactly once per Streamlit session.
"""

from __future__ import annotations

import streamlit as st

from src.dashboard.data_source import DataSource


@st.cache_resource(show_spinner="Connecting to the HATF model...")
def get_source() -> DataSource:
    """Return the shared data source."""
    return DataSource()


def week_selector(source: DataSource, key: str, label: str = "Course week") -> int:
    """Week slider shared by the cohort and student pages.

    The selection is stored in ``st.session_state`` so moving between pages keeps
    the reviewer on the same week.
    """
    health = source.health()
    low, high = int(health["min_prediction_week"]), int(health["num_weeks"])
    default = int(st.session_state.get("selected_week", min(low + 3, high)))
    default = min(max(default, low), high)

    week = st.slider(
        label,
        min_value=low,
        max_value=high,
        value=default,
        key=key,
        help=f"Predictions use weeks 1..t only. Week {low} is the earliest supported.",
    )
    st.session_state["selected_week"] = int(week)
    return int(week)
