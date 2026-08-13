"""Research & Model Card - the research-to-product story.

Where the paper ends and this proof of concept begins, stated plainly.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st  # noqa: E402

from src.dashboard.components.theme import (  # noqa: E402
    bootstrap_page,
    metric_row,
    render_sidebar,
    responsible_ai_banner,
    section,
)
from src.dashboard.session import get_source  # noqa: E402

bootstrap_page("Research & Model Card")
source = get_source()
render_sidebar(source)

st.title("Research & Model Card")
responsible_ai_banner()

try:
    card = source.model_card()
except Exception as exc:  # noqa: BLE001
    st.error(f"Model card is not available yet: {exc}")
    st.stop()

research = card["research_connection"]

# ---------------------------------------------------------------------------
# The paper
# ---------------------------------------------------------------------------

st.markdown(f"## {research['paper_title']}")
st.caption(f"Status: {research['status']} · {research['author_note']}")

st.markdown(
    """
The paper introduces the **Hybrid Attention Temporal Framework (HATF)** for predicting student
dropout risk early in a course, from the behavioural traces a Learning Management System already
collects. It combines multi-scale temporal convolution, recurrent sequence modelling and temporal
attention, with Bayesian-style uncertainty estimation and fairness-aware evaluation.

**This application is the product side of that work.** It takes the architecture and evaluation
protocol from the paper and builds the thing an institution would actually use: an API, an educator
dashboard, an explanation for every score, and an explicit human-in-the-loop framing.
"""
)

st.warning(
    f"**On results.** {research['poc_relationship']} The paper reports strong results on real LMS "
    "datasets; the numbers in this application are this POC's own measurements on synthetic data and "
    "should not be read as a reproduction of the paper's results.",
    icon="📄",
)

st.divider()

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

section("How HATF works", "Each block maps onto a component described in the paper.")

st.code(
    """weekly engagement sequence   (batch, weeks, features)
        |
        |   multi-scale CAUSAL 1-D convolutions, kernels {1, 3, 7}
        |   -> very short / short / medium-term behavioural change
        v
        |   unidirectional LSTM
        |   -> longer-range sequential dependency
        v
        |   multi-head attention over weeks (padding masked)
        |   -> which weeks this assessment rests on
        v
    context vector  (+ residual last state, + course embedding)
        |
        |   MLP head, dropout kept ACTIVE at inference
        |   -> Monte Carlo Dropout posterior over the risk score
        v
    risk probability + uncertainty + attention map""",
    language="text",
)

architecture = card["architecture"]
metric_row(
    [
        ("Parameters", f"{architecture['num_parameters']:,}", "Small by design - trains on a laptop CPU."),
        ("Weekly features", str(architecture["num_features"]), "Activity, assessment and interaction signals."),
        ("Conv kernels", str(architecture["conv_kernel_sizes"]), "Multi-scale temporal encoder."),
        ("Attention heads", str(architecture["attention_heads"]), "Temporal attention over course weeks."),
        ("Hidden size", str(architecture["hidden_size"]), "LSTM and attention width."),
    ]
)

st.markdown(
    f"""
Two implementation decisions are worth pointing out:

- **Causal convolutions.** Each convolution is left-padded, so week *t* can never see week *t+1*.
  A standard same-padded convolution would silently leak future behaviour into an early-week
  prediction - which would inflate exactly the metric this system exists to report.
- **Sensitive attributes are {"used as" if architecture['sensitive_attributes_in_model'] else "excluded from"}
  model inputs.** The static features actually fed to the network are
  `{architecture['static_features_used']}`. Fairness is then *measured* across gender, age group and
  academic background rather than assumed away.
"""
)

st.divider()

# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------

try:
    baselines = source.metrics().get("baselines")
except Exception:  # noqa: BLE001 - the page must render without this section
    baselines = None

if baselines:
    section(
        "Does HATF actually beat the alternatives?",
        f"Every model trained under identical conditions on the same "
        f"{baselines['test_students']} held-out students. Ablations of HATF are marked.",
    )

    import pandas as pd

    table = pd.DataFrame(
        [
            {
                "Model": name,
                "ROC-AUC": row["auc_roc"],
                "F1": row["f1_score"],
                "Precision": row["precision"],
                "Recall": row["recall"],
                f"Week-{row['early_week']} AUC": row["early_week_auc"],
                "Parameters": row["parameters"],
                "Kind": row["family"],
            }
            for name, row in baselines["results"].items()
        ]
    )
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(column, format="%.4f")
            for column in table.columns
            if column not in ("Model", "Parameters", "Kind")
        },
    )
    st.caption(baselines["note"])

    st.divider()

# ---------------------------------------------------------------------------
# From research to product
# ---------------------------------------------------------------------------

section("From research to product")

story = {
    "Research contribution": "Architecture, early-prediction protocol, fairness-aware evaluation.",
    "Engineering contribution": "Reproducible synthetic data, leakage-controlled feature pipeline, "
    "single checkpoint serving every prediction week, REST API, educator dashboard.",
    "Product contribution": "Explanation for every score, uncertainty surfaced instead of hidden, "
    "human-in-the-loop framing, supportive language, advisor actions.",
}
for title, body in story.items():
    st.markdown(f"**{title}** — {body}")

st.divider()

# ---------------------------------------------------------------------------
# Model card proper
# ---------------------------------------------------------------------------

left, right = st.columns(2)

with left:
    section("Intended use")
    st.markdown(f"- {card['intended_use']['primary']}")
    for user in card["intended_use"]["users"]:
        st.markdown(f"  - {user}")

    section("Out of scope")
    for item in card["out_of_scope_use"]:
        st.markdown(f"- {item}")

with right:
    section("Measured performance", "Held-out test students, synthetic data.")
    performance = card["performance_summary"]
    st.markdown(
        f"""
| Metric | Value |
| --- | --- |
| ROC-AUC | {performance['auc_roc']:.3f} |
| F1 | {performance['f1_score']:.3f} |
| Precision | {performance['precision']:.3f} |
| Recall | {performance['recall']:.3f} |
| Final-week F1 | {performance['final_week_f1']:.3f} |
| Decision threshold | {performance['decision_threshold']:.2f} |
"""
    )

    section("Uncertainty & fairness")
    uncertainty = card["uncertainty_summary"]
    fairness = card["fairness_summary"]
    st.markdown(
        f"""
| Metric | Value |
| --- | --- |
| MC dropout passes | {uncertainty['mc_samples']} |
| Mean confidence | {uncertainty['mean_confidence']:.1%} |
| Calibration error (ECE) | {uncertainty['expected_calibration_error']:.3f} |
| Sent for human review | {uncertainty['share_flagged_for_review']:.1%} |
| Worst parity gap | {fairness['worst_demographic_parity_difference']:.3f} |
| Worst equalised-odds gap | {fairness['worst_equalized_odds_difference']:.3f} |
| Fairness λ | {fairness['fairness_lambda']} |
"""
    )

st.divider()

limitations, ethics, future = st.columns(3)

with limitations:
    section("Limitations")
    for item in card["limitations"]:
        st.markdown(f"- {item}")

with ethics:
    section("Ethics")
    st.markdown(
        """
- Students are described as *possibly benefiting from support*, never as failures.
- No automated action is ever taken; an educator decides.
- Uncertainty is surfaced, not hidden behind a confident-looking number.
- Group fairness is measured and published, including where it is unflattering.
- No real student data is used, and the model is not deployment-ready.
"""
    )

with future:
    section("Future work")
    st.markdown(
        """
- Integration with a real LMS (Moodle / Canvas) behind institutional governance.
- Multimodal signals such as forum text.
- Federated learning across institutions so data never leaves campus.
- Intervention tracking: did the outreach actually help?
- Longitudinal evaluation across multiple cohorts.
- Longer term, the same temporal-risk framing could extend to other sequential
  human-behaviour domains - that is future research, not part of this POC.
"""
    )

st.divider()
st.info(card["responsible_ai_note"], icon="🤝")

with st.expander("Full model card JSON (what `GET /model-card` returns)"):
    st.json(card)
