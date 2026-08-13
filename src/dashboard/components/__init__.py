"""Reusable dashboard UI pieces."""

from src.dashboard.components.charts import (
    attention_chart,
    confidence_bucket_chart,
    group_rate_chart,
    indicator_chart,
    risk_distribution_chart,
    trajectory_chart,
    uncertainty_histogram,
    weekwise_metric_chart,
)
from src.dashboard.components.theme import (
    RISK_COLORS,
    bootstrap_page,
    metric_row,
    render_sidebar,
    responsible_ai_banner,
    risk_pill,
    section,
)

__all__ = [
    "RISK_COLORS",
    "attention_chart",
    "bootstrap_page",
    "confidence_bucket_chart",
    "group_rate_chart",
    "indicator_chart",
    "metric_row",
    "render_sidebar",
    "responsible_ai_banner",
    "risk_distribution_chart",
    "risk_pill",
    "section",
    "trajectory_chart",
    "uncertainty_histogram",
    "weekwise_metric_chart",
]
