"""Explanation generation for a single student's risk assessment.

An early-warning score an advisor cannot interrogate is not usable, so every
prediction ships with four things:

1. **Which weeks mattered** - read directly from the model's attention weights.
2. **Which behaviours mattered** - measured by *feature occlusion*: replace one
   feature with the cohort average across the observed weeks, re-run the model,
   and record how far the risk moves. This is model-faithful (it asks the model,
   rather than describing the data), cheap (one forward pass per feature) and
   stable enough to show a non-technical user.
3. **What the numbers actually are** - each indicator is reported in real units
   next to the cohort average, so "disengaging" is never an unsupported claim.
4. **What to do next** - supportive, concrete advisor actions, plus an explicit
   statement of how confident the model is.

Occlusion importance is a *sensitivity* measure, not a causal attribution: it
says how much this model's output depends on a signal, not that the signal
caused the outcome. That distinction is stated in the output payload itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from src.data.schemas import FEATURE_SPECS, FeatureSpec
from src.features.sequence_utils import truncate_sequences
from src.models.uncertainty import uncertainty_level

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps predict.py free of a cycle
    from src.models.predict import HATFPredictor, PredictionResult

RESPONSIBLE_AI_NOTE = (
    "This is a decision-support signal, not a judgement about the student. It highlights "
    "a possible opportunity for timely support and should be reviewed by an educator or "
    "advisor alongside context the LMS cannot see."
)

METHOD_NOTE = (
    "Important weeks come from the model's attention weights. Indicator impact is measured "
    "by occlusion: each signal is replaced with the cohort average and the change in risk is "
    "recorded. This shows what the model is sensitive to - it is not a causal claim."
)

#: Advisor actions keyed by the feature family that dominates the explanation.
GROUP_ACTIONS: dict[str, list[str]] = {
    "activity": [
        "Send a short, friendly check-in to ask how the course is going.",
        "Share a catch-up plan for the material covered in the weeks with lowest activity.",
        "Ask whether timetable, workload or access issues are getting in the way.",
    ],
    "assessment": [
        "Review upcoming assessment deadlines with the student and agree a realistic plan.",
        "Offer academic support: office hours, tutoring, or a worked review of recent work.",
        "Check whether an extension or resubmission opportunity would help.",
    ],
    "interaction": [
        "Invite the student into a study group or a discussion thread they can contribute to.",
        "Connect the student with a peer mentor.",
        "Ask directly whether they have someone to turn to when they get stuck.",
    ],
    "temporal": [
        "Ask whether their routine has changed - work shifts, caring responsibilities, a timetable clash.",
        "Suggest agreeing one fixed study slot a week, and check whether it holds.",
        "Point them at material they can work through at whatever time actually suits them.",
    ],
}

LOW_RISK_ACTIONS = [
    "No action needed right now - engagement is in line with the cohort.",
    "Keep monitoring; the weekly view will surface any change early.",
]


def _spec_lookup() -> dict[str, FeatureSpec]:
    return {spec.name: spec for spec in FEATURE_SPECS}


def _format_value(value: float, unit: str) -> str:
    """Render a raw feature value in a way an educator can read."""
    if unit == "0/1 flag":
        return f"{value:.2f}"
    if unit == "%":
        return f"{value:.0f}%"
    if unit in ("0-1 score",):
        return f"{value:.2f}"
    if abs(value) >= 10:
        return f"{value:.0f}"
    return f"{value:.1f}"


@torch.no_grad()
def occlusion_importance(
    predictor: "HATFPredictor", row: int, week: int
) -> np.ndarray:
    """Change in predicted risk when each feature is replaced by the cohort average.

    Args:
        predictor: Loaded predictor (supplies the model and the scaled features).
        row: Dataset row index of the student.
        week: Prediction week.

    Returns:
        ``(F,)`` array. Positive means the feature is pushing the risk *up*
        relative to a student who was average on that signal.
    """
    model = predictor.model
    model.eval()

    sequence = predictor.dataset.x_scaled[row][None, ...]
    x_truncated, mask = truncate_sequences(sequence, week)
    x_tensor = torch.from_numpy(x_truncated)
    mask_tensor = torch.from_numpy(mask)
    static_tensor = torch.from_numpy(predictor.dataset.static[row][None, ...])

    baseline = float(model(x_tensor, mask_tensor, static_tensor).probability.item())

    num_features = x_tensor.shape[2]
    # One batched pass: F copies of the sequence, each with a different feature
    # zeroed (zero == the training-cohort mean in standardised space).
    variants = x_tensor.repeat(num_features, 1, 1)
    for feature_idx in range(num_features):
        variants[feature_idx, :, feature_idx] = 0.0

    occluded = model(
        variants,
        mask_tensor.repeat(num_features, 1),
        static_tensor.repeat(num_features, 1),
    ).probability.numpy()

    return baseline - occluded


def build_indicators(
    predictor: "HATFPredictor", row: int, week: int, top_k: int
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Rank behavioural indicators by their measured effect on this prediction.

    Returns:
        ``(risk_indicators, protective_indicators)`` - both sorted by absolute
        impact, capped at ``top_k``.
    """
    dataset = predictor.dataset
    specs = _spec_lookup()
    feature_names = dataset.feature_names
    impacts = occlusion_importance(predictor, row, week)

    # Compare the recent window (up to three weeks) against the same weeks of the
    # training cohort, so "below average" is a like-for-like statement.
    window_start = max(week - 3, 0)
    cohort_mean = np.asarray(dataset.metadata["cohort_week_mean"], dtype=float)
    student_recent = dataset.x_raw[row, window_start:week, :].mean(axis=0)
    cohort_recent = cohort_mean[window_start:week, :].mean(axis=0)

    entries: list[dict[str, object]] = []
    for idx, name in enumerate(feature_names):
        spec = specs[name]
        observed = float(student_recent[idx])
        cohort = float(cohort_recent[idx])
        difference = observed - cohort

        if abs(difference) < 1e-9:
            comparison = "in line with the cohort average"
        elif difference < 0:
            comparison = "below the cohort average"
        else:
            comparison = "above the cohort average"

        # Is this student's value on the *concerning* side of the cohort for this
        # signal? Fewer logins is concerning; fewer late submissions is not.
        concerning = (difference > 0) if spec.risk_direction > 0 else (difference < 0)

        entries.append(
            {
                "feature": name,
                "label": spec.label,
                "group": spec.group,
                "unit": spec.unit,
                "impact_on_risk": round(float(impacts[idx]), 4),
                "direction": "increases risk" if impacts[idx] > 0 else "reduces risk",
                "observed_value": round(observed, 2),
                "cohort_average": round(cohort, 2),
                "observed_display": _format_value(observed, spec.unit),
                "cohort_display": _format_value(cohort, spec.unit),
                "comparison": comparison,
                "window": f"weeks {window_start + 1}-{week}",
                "higher_is_better": spec.risk_direction < 0,
                "concerning_side": bool(concerning),
            }
        )

    # Only surface a signal as a driver when the two independent pieces of
    # evidence agree: the model is sensitive to it in that direction, AND the
    # student's actual value sits on the corresponding side of the cohort.
    #
    # Without this check the explanation happily produced lines like "late
    # submissions is below the cohort average, and this contributes to risk",
    # which is incoherent to an educator and correctly destroys their trust in
    # everything else on the page. Occlusion alone cannot tell the difference:
    # a positive sensitivity says the model leans on a feature, not that the
    # student's value on it is bad.
    risk_entries = sorted(
        (e for e in entries if float(e["impact_on_risk"]) > 0 and e["concerning_side"]),
        key=lambda e: float(e["impact_on_risk"]),
        reverse=True,
    )[:top_k]
    protective_entries = sorted(
        (e for e in entries if float(e["impact_on_risk"]) < 0 and not e["concerning_side"]),
        key=lambda e: float(e["impact_on_risk"]),
    )[:top_k]
    return risk_entries, protective_entries


#: A week's attention must exceed the uniform weight by this fraction before we
#: are willing to call it "important". Softmax attention is never exactly flat,
#: and reporting a 0.201-vs-0.199 difference as a finding would be noise dressed
#: up as insight.
ATTENTION_CONCENTRATION_TOLERANCE = 0.15


def attention_is_concentrated(attention: np.ndarray) -> bool:
    """True when attention meaningfully favours some weeks over others.

    Compares the observed spread against the uniform weight ``1/T``. On this
    synthetic cohort the answer is usually *False* - see ``docs/LIMITATIONS.md``.
    """
    if attention.size < 2:
        return False
    uniform = 1.0 / attention.size
    return bool((attention.max() - attention.min()) > ATTENTION_CONCENTRATION_TOLERANCE * uniform)


def top_attention_weeks(attention: np.ndarray, top_k: int) -> list[dict[str, float]]:
    """The ``top_k`` weeks the model attended to most, largest first."""
    order = np.argsort(attention)[::-1][:top_k]
    return [
        {"week": int(i + 1), "attention_weight": round(float(attention[i]), 4)}
        for i in sorted(order.tolist(), key=lambda i: -attention[i])
    ]


def _join_weeks(weeks: list[int]) -> str:
    """'3, 4 and 5' - readable week lists."""
    labels = [str(w) for w in weeks]
    if len(labels) == 1:
        return f"week {labels[0]}"
    return "weeks " + ", ".join(labels[:-1]) + f" and {labels[-1]}"


def build_narrative(
    prediction: "PredictionResult",
    attention_weeks: list[dict[str, float]],
    risk_indicators: list[dict[str, object]],
    protective_indicators: list[dict[str, object]],
    attention_concentrated: bool = True,
) -> str:
    """Compose the educator-facing explanation paragraph."""
    percent = f"{prediction.risk_probability * 100:.0f}%"
    weeks = [int(item["week"]) for item in attention_weeks]

    if prediction.risk_level == "high":
        opening = (
            f"At week {prediction.week}, this student's engagement pattern places them in the "
            f"higher-risk band (risk score {percent}). They may benefit from proactive outreach."
        )
    elif prediction.risk_level == "medium":
        opening = (
            f"At week {prediction.week}, this student shows some early warning signs "
            f"(risk score {percent}). This is an opportunity for a light-touch check-in."
        )
    else:
        opening = (
            f"At week {prediction.week}, this student's engagement looks broadly healthy "
            f"(risk score {percent}). No concerns stand out."
        )

    if not weeks:
        attention_sentence = ""
    elif attention_concentrated:
        attention_sentence = (
            f" The model weighs {_join_weeks(weeks)} most heavily when assessing this student."
        )
    else:
        # Claiming a favourite week when the weights are 0.201 vs 0.199 would be
        # inventing a finding. Say what is actually true instead.
        attention_sentence = (
            " The model draws on the whole history so far fairly evenly rather than singling out "
            "any particular week."
        )

    if risk_indicators:
        phrases = [
            f"{item['label'].lower()} is {item['comparison']} "
            f"({item['observed_display']} vs {item['cohort_display']} over {item['window']})"
            for item in risk_indicators[:3]
        ]
        driver_sentence = " The signals contributing most are that " + "; ".join(phrases) + "."
    else:
        driver_sentence = " No individual signal is pushing this student's risk upward."

    if protective_indicators and prediction.risk_level != "low":
        protective_sentence = (
            f" On the positive side, {protective_indicators[0]['label'].lower()} is "
            f"{protective_indicators[0]['comparison']}."
        )
    else:
        protective_sentence = ""

    if prediction.requires_human_review:
        confidence_sentence = (
            f" Model confidence is {prediction.confidence_score:.0%} and uncertainty is "
            f"{prediction.uncertainty_level} ({prediction.review_reason}), so advisor review is "
            "recommended before acting on this score."
        )
    else:
        confidence_sentence = (
            f" Model confidence is {prediction.confidence_score:.0%} with {prediction.uncertainty_level} "
            "uncertainty - repeated stochastic passes agree on this estimate."
        )

    return opening + attention_sentence + driver_sentence + protective_sentence + confidence_sentence


def recommend_actions(
    prediction: "PredictionResult", risk_indicators: list[dict[str, object]]
) -> list[str]:
    """Supportive, concrete next steps for an advisor."""
    if prediction.risk_level == "low" and not prediction.requires_human_review:
        return list(LOW_RISK_ACTIONS)

    # Rank feature families by their total measured contribution to this prediction.
    weight_by_group: dict[str, float] = {}
    for item in risk_indicators:
        weight_by_group[str(item["group"])] = weight_by_group.get(str(item["group"]), 0.0) + float(
            item["impact_on_risk"]
        )
    ordered_groups = sorted(weight_by_group, key=lambda g: weight_by_group[g], reverse=True)

    actions: list[str] = []
    for group in ordered_groups[:2]:
        actions.extend(GROUP_ACTIONS.get(group, [])[:2])
    if not actions:
        actions.append("Check in with the student to understand how the course is going.")

    if prediction.requires_human_review:
        actions.append(
            "Treat this flag as a prompt to look, not a conclusion - the model is not confident here."
        )
    if prediction.risk_level == "high":
        actions.append(
            "If the risk stays elevated next week, escalate to the student success team."
        )
    return actions


def explain_student(
    predictor: "HATFPredictor",
    student_id: str,
    week: int,
    prediction: "PredictionResult | None" = None,
) -> dict[str, object]:
    """Produce the full explanation payload for one student at one week.

    Args:
        predictor: Loaded :class:`~src.models.predict.HATFPredictor`.
        student_id: Student to explain.
        week: Prediction week (``>= features.min_prediction_week``).
        prediction: Reuse an existing prediction instead of recomputing it.

    Returns:
        A JSON-serialisable explanation.
    """
    config = predictor.config
    week = predictor._validate_week(week)  # noqa: SLF001 - single shared validator
    row = predictor.dataset.index_of(student_id)

    prediction = prediction or predictor.predict_one(student_id, week)
    attention = predictor.attention_weights(student_id, week)
    attention_weeks = top_attention_weeks(attention, config.inference.top_k_attention_weeks)
    concentrated = attention_is_concentrated(attention)
    risk_indicators, protective_indicators = build_indicators(
        predictor, row, week, config.inference.top_k_indicators
    )

    return {
        "student_id": student_id,
        "week": week,
        "risk_probability": round(prediction.risk_probability, 4),
        "risk_level": prediction.risk_level,
        "confidence_score": round(prediction.confidence_score, 4),
        "uncertainty_std": round(prediction.uncertainty_std, 4),
        "uncertainty_level": uncertainty_level(
            prediction.uncertainty_std, config.inference.uncertainty_review_threshold
        ),
        "requires_human_review": prediction.requires_human_review,
        "review_reason": prediction.review_reason,
        "decision_threshold": round(predictor.decision_threshold, 4),
        "top_attention_weeks": attention_weeks,
        "attention_is_concentrated": concentrated,
        "attention_spread": round(float(attention.max() - attention.min()), 4),
        # Adaptive time windows: which temporal scale the model chose to read
        # this student through. Varies far more than attention does here.
        "temporal_window_usage": predictor.window_usage(student_id, week),
        "attention_weights": [
            {"week": int(i + 1), "weight": round(float(value), 4)}
            for i, value in enumerate(attention)
        ],
        "top_behavioral_indicators": risk_indicators,
        "protective_indicators": protective_indicators,
        "natural_language_explanation": build_narrative(
            prediction, attention_weeks, risk_indicators, protective_indicators, concentrated
        ),
        "recommended_actions": recommend_actions(prediction, risk_indicators),
        "method_note": METHOD_NOTE,
        "responsible_ai_note": RESPONSIBLE_AI_NOTE,
    }


def save_attention_plot(
    attention: np.ndarray, student_id: str, week: int, path, risk_probability: float | None = None
) -> None:
    """Render the attention timeline to a PNG (used for the README artifact)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weeks = np.arange(1, len(attention) + 1)
    concentrated = attention_is_concentrated(attention)

    # Only colour "important" weeks when there really are any. Highlighting the
    # top three of a flat distribution invents a finding out of rounding noise.
    if concentrated:
        highlight = attention >= np.sort(attention)[-min(3, len(attention))]
        colours = ["#c2410c" if flag else "#94a3b8" for flag in highlight]
    else:
        colours = ["#94a3b8"] * len(attention)

    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.bar(weeks, attention, color=colours, width=0.68)
    ax.axhline(1.0 / len(attention), color="#475569", linestyle="--", linewidth=1.2)
    ax.annotate(
        "uniform attention",
        xy=(weeks[-1] + 0.35, 1.0 / len(attention)),
        fontsize=8,
        color="#475569",
        va="center",
    )
    ax.set_xlabel("Course week")
    ax.set_ylabel("Attention weight")
    title = f"Which weeks the model attends to - {student_id} at week {week}"
    if risk_probability is not None:
        title += f"  (risk {risk_probability:.0%})"
    ax.set_title(title, fontsize=11)
    if not concentrated:
        ax.text(
            0.5,
            -0.28,
            f"Attention is effectively uniform (spread {attention.max() - attention.min():.3f}) - "
            "no week is singled out on this synthetic cohort.",
            transform=ax.transAxes,
            ha="center",
            fontsize=8.5,
            color="#475569",
        )
    ax.set_ylim(0, max(attention.max() * 1.35, 1.6 / len(attention)))
    ax.set_xticks(weeks)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
