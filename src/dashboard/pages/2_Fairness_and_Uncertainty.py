"""Fairness and Uncertainty - the "should you trust this?" page.

Both reports are computed from held-out predictions by the training pipeline and
read straight from the artifacts. Nothing on this page is hard-coded, including
the unflattering numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.dashboard.components.charts import (  # noqa: E402
    confidence_bucket_chart,
    group_rate_chart,
    uncertainty_histogram,
    weekwise_metric_chart,
)
from src.dashboard.components.theme import (  # noqa: E402
    bootstrap_page,
    metric_row,
    render_sidebar,
    responsible_ai_banner,
    section,
)
from src.dashboard.session import get_source  # noqa: E402

bootstrap_page("Fairness & Uncertainty")
source = get_source()
render_sidebar(source)

st.title("Fairness & Uncertainty")
st.caption(
    "Measured on held-out test students. Fairness is evaluated at the final course week so "
    "each student is counted exactly once."
)
responsible_ai_banner()

try:
    fairness = source.fairness()
    metrics = source.metrics()
except Exception as exc:  # noqa: BLE001 - surface a helpful message, not a traceback
    st.error(f"Reports are not available yet: {exc}")
    st.stop()

uncertainty = metrics["uncertainty"]
weekwise = metrics["weekwise"]["weeks"]

overview, fairness_tab, uncertainty_tab = st.tabs(
    ["Early-warning performance", "Fairness across groups", "Uncertainty & calibration"]
)

# ---------------------------------------------------------------------------
# Performance over time
# ---------------------------------------------------------------------------

with overview:
    overall = metrics["overall"]
    pooled = overall["pooled_all_weeks"]
    metric_row(
        [
            ("ROC-AUC", f"{pooled['auc_roc']:.3f}", "Pooled across every prediction week."),
            ("F1", f"{pooled['f1_score']:.3f}", f"At the tuned threshold {overall['decision_threshold']:.2f}."),
            ("Precision", f"{pooled['precision']:.3f}", "Of students flagged, how many did drop out."),
            ("Recall", f"{pooled['recall']:.3f}", "Of students who dropped out, how many were flagged."),
            (
                "Usable from",
                f"Week {overall['earliest_week_reaching_f1_target']}"
                if overall.get("earliest_week_reaching_f1_target")
                else "Not reached",
                f"First week whose F1 reaches {overall['f1_target_used']:.2f}.",
            ),
        ]
    )

    section(
        "Performance by prediction week",
        "The honest picture of how early this system becomes useful: each point uses only "
        "weeks 1..t of every student's history.",
    )
    weeks = [int(v["week"]) for v in weekwise.values()]
    order = np.argsort(weeks)
    values = list(weekwise.values())
    st.plotly_chart(
        weekwise_metric_chart(
            [weeks[i] for i in order],
            {
                name: [float(values[i][name]) for i in order]
                for name in ("f1_score", "auc_roc", "precision", "recall")
            },
        ),
        use_container_width=True,
    )

    table = pd.DataFrame(
        [
            {
                "Week": v["week"],
                "F1": v["f1_score"],
                "ROC-AUC": v["auc_roc"],
                "Precision": v["precision"],
                "Recall": v["recall"],
                "Flagged": v["positive_rate"],
                "n": v["n"],
            }
            for v in sorted(values, key=lambda v: v["week"])
        ]
    )
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(column, format="%.3f")
            for column in ("F1", "ROC-AUC", "Precision", "Recall", "Flagged")
        },
    )

# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------

with fairness_tab:
    summary = fairness["summary"]
    metric_row(
        [
            (
                "Worst demographic parity gap",
                f"{summary['worst_demographic_parity_difference']:.3f}",
                "Largest gap in flag rate between two reliable groups of the same attribute.",
            ),
            (
                "Worst equalised-odds gap",
                f"{summary['worst_equalized_odds_difference']:.3f}",
                "Largest TPR or FPR gap between reliable groups.",
            ),
            (
                "Largest gap in",
                str(summary["attribute_with_largest_parity_gap"]),
                "Attribute with the widest flag-rate gap.",
            ),
            (
                "Students evaluated",
                f"{fairness['n_evaluated']:,}",
                "Held-out test students, one row each.",
            ),
        ]
    )

    st.caption(fairness["interpretation_note"])

    attribute = st.selectbox("Sensitive attribute", list(fairness["attributes"].keys()))
    report = fairness["attributes"][attribute]
    groups = report["groups"]

    st.markdown(
        f"**Demographic parity difference:** {report['demographic_parity_difference']:.3f} · "
        f"**Parity ratio:** {report['demographic_parity_ratio']:.3f} · "
        f"**TPR gap:** {report['equalized_odds_tpr_difference']:.3f} · "
        f"**FPR gap:** {report['equalized_odds_fpr_difference']:.3f}"
    )
    st.caption(
        f"Gaps computed over {report['gaps_computed_over']} "
        f"({report['n_reliable_groups']} of {report['n_groups']} groups have at least "
        f"{fairness['min_group_size']} students). Greyed-out bars are groups too small to be reliable."
    )

    columns = st.columns(3)
    with columns[0]:
        st.plotly_chart(
            group_rate_chart(
                groups,
                "positive_prediction_rate",
                "Flag rate by group",
                reference=fairness["overall_positive_prediction_rate"],
            ),
            use_container_width=True,
        )
    with columns[1]:
        st.plotly_chart(
            group_rate_chart(groups, "true_positive_rate", "True positive rate by group"),
            use_container_width=True,
        )
    with columns[2]:
        st.plotly_chart(
            group_rate_chart(groups, "false_positive_rate", "False positive rate by group"),
            use_container_width=True,
        )

    st.plotly_chart(
        group_rate_chart(
            groups,
            "base_rate",
            "Actual dropout rate by group (the ground truth the model is trying to match)",
            reference=fairness["overall_base_rate"],
        ),
        use_container_width=True,
    )

    detail = pd.DataFrame(
        [
            {
                "Group": name,
                "n": stats["n"],
                "Reliable": stats["reliable"],
                "Flag rate": stats["positive_prediction_rate"],
                "Actual dropout rate": stats["base_rate"],
                "TPR": stats["true_positive_rate"],
                "FPR": stats["false_positive_rate"],
                "Precision": stats["precision"],
                "F1": stats["f1_score"],
            }
            for name, stats in groups.items()
        ]
    )
    st.dataframe(
        detail,
        use_container_width=True,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(column, format="%.3f")
            for column in ("Flag rate", "Actual dropout rate", "TPR", "FPR", "Precision", "F1")
        },
    )

    context = fairness.get("context", {})
    st.info(
        "**How fairness is handled here.** Sensitive attributes are "
        + ("**used as** " if context.get("sensitive_attributes_in_model") else "**excluded from** ")
        + "model inputs, and an in-batch demographic-parity penalty is applied during training "
        f"with weight λ = {context.get('fairness_lambda', 'n/a')}. Excluding an attribute does not "
        "make a model fair - correlated behaviour still carries the signal - which is exactly why "
        "these numbers are measured and published rather than assumed.",
        icon="⚖️",
    )

# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------

with uncertainty_tab:
    metric_row(
        [
            ("Mean confidence", f"{uncertainty['mean_confidence']:.1%}", "Across all held-out predictions."),
            (
                "Mean uncertainty",
                f"±{uncertainty['mean_uncertainty_std']:.3f}",
                f"Std across {uncertainty['mc_samples']} Monte Carlo Dropout passes.",
            ),
            (
                "Calibration error",
                f"{uncertainty['expected_calibration_error']:.3f}",
                "Expected Calibration Error - gap between stated confidence and observed accuracy.",
            ),
            (
                "Sent for human review",
                f"{uncertainty['share_flagged_for_review']:.1%}",
                "Share of predictions the system declines to stand behind on its own.",
            ),
        ]
    )

    left, right = st.columns(2)
    with left:
        section(
            "How certain is the model, prediction by prediction?",
            "Everything to the right of the dashed line is escalated for advisor review.",
        )
        week = int(st.session_state.get("selected_week", 5))
        cohort = source.cohort(week)
        st.plotly_chart(
            uncertainty_histogram(
                cohort["uncertainty_std"],
                review_threshold=float(source.health()["uncertainty_review_threshold"]),
            ),
            use_container_width=True,
        )
        st.caption(f"Cohort predictions at week {week}.")

    with right:
        section(
            "Does higher confidence mean higher accuracy?",
            "If the uncertainty estimate is working, the bars should rise from left to right.",
        )
        st.plotly_chart(
            confidence_bucket_chart(uncertainty["confidence_buckets"]), use_container_width=True
        )

    by_outcome = uncertainty["uncertainty_by_outcome"]
    st.markdown(
        f"**Uncertainty by actual outcome** - students who dropped out: "
        f"±{by_outcome['dropout']:.3f}; students who were retained: ±{by_outcome['retained']:.3f}."
    )

    st.info(
        "**Why uncertainty is shown at all.** A single probability tells an advisor what the model "
        "thinks but not how firmly. Monte Carlo Dropout runs the network several times with dropout "
        "active; when those passes disagree, the system says so and asks for human review instead of "
        "presenting a confident-looking number it cannot support.",
        icon="🎯",
    )
