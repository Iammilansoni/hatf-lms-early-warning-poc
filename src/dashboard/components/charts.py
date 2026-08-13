"""Plotly charts used across the dashboard.

Chart choices favour legibility for a non-technical reader: bars for
comparisons, one line with a shaded uncertainty band for trajectories, and
explicit reference lines wherever a threshold is being applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components.theme import RISK_COLORS

NEUTRAL = "#94a3b8"
ACCENT = "#1d4ed8"
GRID = "#e2e8f0"

_LAYOUT = dict(
    template="simple_white",
    margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(font_size=12),
    font=dict(size=13),
)


def risk_distribution_chart(probabilities: pd.Series, threshold: float) -> go.Figure:
    """Histogram of cohort risk scores with the decision threshold marked."""
    figure = go.Figure()
    figure.add_trace(
        go.Histogram(
            x=probabilities,
            nbinsx=25,
            marker=dict(color=ACCENT, opacity=0.75, line=dict(width=1, color="white")),
            name="Students",
            hovertemplate="Risk %{x:.0%}<br>%{y} students<extra></extra>",
        )
    )
    figure.add_vline(
        x=threshold,
        line=dict(color="#334155", dash="dash", width=2),
        annotation_text=f"Flag threshold {threshold:.2f}",
        annotation_position="top right",
    )
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Predicted dropout risk",
        yaxis_title="Students",
        showlegend=False,
        height=320,
    )
    figure.update_xaxes(tickformat=".0%")
    return figure


def trajectory_chart(
    weeks: list[int],
    probabilities: list[float],
    lower: list[float] | None,
    upper: list[float] | None,
    threshold: float,
    medium_band: float,
    high_band: float,
) -> go.Figure:
    """Risk over time with an uncertainty band and the risk-band boundaries."""
    figure = go.Figure()

    if lower is not None and upper is not None:
        figure.add_trace(
            go.Scatter(
                x=weeks + weeks[::-1],
                y=list(upper) + list(lower)[::-1],
                fill="toself",
                fillcolor="rgba(29,78,216,0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name="Uncertainty range",
            )
        )

    figure.add_trace(
        go.Scatter(
            x=weeks,
            y=probabilities,
            mode="lines+markers",
            line=dict(color=ACCENT, width=3),
            marker=dict(size=9),
            name="Risk score",
            hovertemplate="Week %{x}<br>Risk %{y:.0%}<extra></extra>",
        )
    )

    for value, label, colour in (
        (medium_band, "Medium band", RISK_COLORS["medium"]),
        (high_band, "High band", RISK_COLORS["high"]),
    ):
        figure.add_hline(
            y=value,
            line=dict(color=colour, dash="dot", width=1.5),
            annotation_text=label,
            annotation_position="right",
            annotation_font_size=11,
        )
    figure.add_hline(
        y=threshold, line=dict(color="#334155", dash="dash", width=1.5),
        annotation_text=f"Flag threshold {threshold:.2f}", annotation_position="left",
        annotation_font_size=11,
    )

    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Course week",
        yaxis_title="Predicted dropout risk",
        showlegend=False,
        height=360,
        yaxis=dict(range=[0, 1], tickformat=".0%"),
    )
    figure.update_xaxes(dtick=1)
    return figure


def attention_chart(weights: list[dict[str, float]], top_weeks: list[int]) -> go.Figure:
    """Attention weight per week, with the most-attended weeks highlighted."""
    weeks = [int(item["week"]) for item in weights]
    values = [float(item["weight"]) for item in weights]
    colours = ["#c2410c" if week in top_weeks else NEUTRAL for week in weeks]

    figure = go.Figure(
        go.Bar(
            x=weeks,
            y=values,
            marker=dict(color=colours),
            hovertemplate="Week %{x}<br>Attention %{y:.1%}<extra></extra>",
        )
    )
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Course week",
        yaxis_title="Attention weight",
        showlegend=False,
        height=280,
        yaxis=dict(tickformat=".0%"),
    )
    figure.update_xaxes(dtick=1)
    return figure


def indicator_chart(indicators: list[dict], protective: list[dict]) -> go.Figure:
    """Measured effect of each behavioural signal on this student's risk score."""
    combined = list(reversed(indicators)) + list(protective)
    if not combined:
        return go.Figure()

    labels = [item["label"] for item in combined]
    values = [float(item["impact_on_risk"]) for item in combined]
    colours = [RISK_COLORS["high"] if v > 0 else RISK_COLORS["low"] for v in values]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colours, opacity=0.85),
            hovertemplate="%{y}<br>Effect on risk: %{x:+.1%}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line=dict(color="#334155", width=1))
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Change in risk when this signal is replaced by the cohort average",
        yaxis_title="",
        showlegend=False,
        height=max(240, 46 * len(labels)),
    )
    figure.update_xaxes(tickformat=".0%")
    return figure


def baseline_comparison_chart(results: dict[str, dict]) -> go.Figure:
    """Model ranking from the paper's Table 2 comparison, HATF highlighted."""
    ordered = sorted(results.items(), key=lambda kv: kv[1]["auc_roc"])
    names = [name for name, _ in ordered]
    values = [entry["auc_roc"] for _, entry in ordered]
    colours = [
        ACCENT
        if entry["family"] == "proposed"
        else CHART_COLORS["medium"]
        if entry["family"] == "ablation"
        else NEUTRAL
        for _, entry in ordered
    ]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(color=colours),
            hovertemplate="%{y}<br>ROC-AUC %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="ROC-AUC (held-out test students)",
        yaxis_title="",
        showlegend=False,
        height=max(280, 34 * len(names)),
    )
    figure.update_xaxes(range=[min(values) - 0.02, max(values) + 0.01])
    return figure


def group_rate_chart(
    groups: dict[str, dict], metric: str, title: str, reference: float | None = None
) -> go.Figure:
    """One fairness metric across the groups of a sensitive attribute."""
    names, values, reliable = [], [], []
    for name, stats in groups.items():
        value = stats.get(metric)
        if value is None or not np.isfinite(value):
            continue
        names.append(f"{name} (n={stats['n']})")
        values.append(float(value))
        reliable.append(bool(stats.get("reliable", True)))

    colours = [ACCENT if flag else NEUTRAL for flag in reliable]
    figure = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker=dict(color=colours),
            hovertemplate="%{x}<br>%{y:.1%}<extra></extra>",
        )
    )
    if reference is not None and np.isfinite(reference):
        figure.add_hline(
            y=reference,
            line=dict(color="#334155", dash="dash", width=1.5),
            annotation_text="Cohort overall",
            annotation_position="top left",
            annotation_font_size=11,
        )
    figure.update_layout(
        **_LAYOUT, title=title, yaxis_title="", xaxis_title="", showlegend=False, height=320
    )
    figure.update_yaxes(tickformat=".0%")
    return figure


def uncertainty_histogram(values: pd.Series, review_threshold: float) -> go.Figure:
    """Distribution of MC-dropout standard deviations."""
    figure = go.Figure(
        go.Histogram(
            x=values,
            nbinsx=30,
            marker=dict(color="#7c3aed", opacity=0.75, line=dict(width=1, color="white")),
            hovertemplate="Uncertainty %{x:.3f}<br>%{y} predictions<extra></extra>",
        )
    )
    figure.add_vline(
        x=review_threshold,
        line=dict(color="#334155", dash="dash", width=2),
        annotation_text="Human-review threshold",
        annotation_position="top right",
        annotation_font_size=11,
    )
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Prediction uncertainty (std across MC dropout passes)",
        yaxis_title="Predictions",
        showlegend=False,
        height=320,
    )
    return figure


def confidence_bucket_chart(buckets: list[dict]) -> go.Figure:
    """Observed accuracy within each confidence band."""
    usable = [b for b in buckets if b.get("count", 0) > 0 and np.isfinite(b.get("observed_accuracy", np.nan))]
    if not usable:
        return go.Figure()

    labels = [f"{b['bucket']}\n(n={b['count']})" for b in usable]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=labels,
            y=[b["observed_accuracy"] for b in usable],
            name="Observed accuracy",
            marker=dict(color=ACCENT),
            hovertemplate="%{x}<br>Accuracy %{y:.1%}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=[b["mean_confidence"] for b in usable],
            name="Mean model confidence",
            mode="lines+markers",
            line=dict(color="#c2410c", width=2, dash="dot"),
        )
    )
    figure.update_layout(
        **_LAYOUT,
        yaxis_title="",
        xaxis_title="Model confidence band",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    figure.update_yaxes(tickformat=".0%", range=[0, 1.05])
    return figure


def weekwise_metric_chart(weeks: list[int], series: dict[str, list[float]]) -> go.Figure:
    """How performance changes as more of the course becomes visible."""
    palette = {"f1_score": ACCENT, "auc_roc": "#0f766e", "recall": "#c2410c", "precision": "#7c3aed"}
    figure = go.Figure()
    for name, values in series.items():
        figure.add_trace(
            go.Scatter(
                x=weeks,
                y=values,
                mode="lines+markers",
                name=name.replace("_", " ").upper(),
                line=dict(width=2.5, color=palette.get(name, NEUTRAL)),
                hovertemplate="Week %{x}<br>%{y:.3f}<extra></extra>",
            )
        )
    figure.update_layout(
        **_LAYOUT,
        xaxis_title="Prediction week (uses weeks 1..t only)",
        yaxis_title="Score",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(range=[0, 1]),
    )
    figure.update_xaxes(dtick=1)
    return figure
