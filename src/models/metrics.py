"""Evaluation metrics.

Every number the project reports is computed here from actual held-out
predictions. Nothing is hard-coded, and the week-wise breakdown is deliberately
prominent: for an early-warning system, "how good is it at week 3?" matters far
more than a single headline score computed at the end of the course.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _auc_or_nan(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """ROC-AUC, or NaN when only one class is present (undefined, not zero)."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Standard binary classification metrics at a given decision threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "positive_rate": float(y_pred.mean()) if len(y_pred) else float("nan"),
        "base_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "auc_roc": _auc_or_nan(y_true, y_prob),
        "average_precision": (
            float(average_precision_score(y_true, y_prob))
            if len(np.unique(y_true)) > 1
            else float("nan")
        ),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


#: Recall weight used when choosing the operating threshold.
#:
#: In an early-warning setting the two errors are not symmetric. Missing a
#: student who needed support is a real harm; an unnecessary check-in costs an
#: advisor a few minutes and is, at worst, a friendly email. F2 encodes that
#: asymmetry by weighting recall twice as heavily as precision. Optimising plain
#: F1 here produced a threshold of 0.77 and a recall of 0.53 - technically the
#: F1 argmax, and the wrong product decision.
DEFAULT_BETA = 2.0


def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = DEFAULT_BETA,
    max_flag_rate: float = 0.40,
    grid: np.ndarray | None = None,
    smooth_window: int = 5,
) -> dict[str, float]:
    """Pick the operating threshold on a held-out split.

    Three deliberate choices:

    * **F-beta, not F1** - see :data:`DEFAULT_BETA`.
    * **An advisor-capacity constraint** - unconstrained F2 will happily flag 60%
      of a cohort to buy recall, which is operationally useless: nobody can follow
      up on 60% of their students, and a list that long stops being a signal at
      all. ``max_flag_rate`` caps the share of predictions allowed to be positive.
      This is a product constraint, not a statistical one, and it belongs in the
      open rather than buried in a post-hoc note.
    * **Smoothed argmax** - the raw score-vs-threshold curve is jagged on a few
      hundred students, and taking its literal argmax latches onto one lucky grid
      point that does not generalise. Averaging over a small window of
      neighbouring thresholds picks the middle of a good region instead.

    Fitted on **validation** data only, then applied unchanged to the test split.

    Returns:
        Threshold plus the validation metrics achieved at it.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = grid if grid is not None else np.linspace(0.05, 0.95, 91)

    scores = np.zeros(len(candidates))
    flag_rates = np.zeros(len(candidates))
    for i, threshold in enumerate(candidates):
        predictions = (y_prob >= threshold).astype(int)
        scores[i] = fbeta_score(y_true, predictions, beta=beta, zero_division=0)
        flag_rates[i] = predictions.mean()

    window = max(1, min(smooth_window, len(candidates)))
    if window > 1:
        padded = np.pad(scores, window // 2, mode="edge")
        smoothed = np.convolve(padded, np.ones(window) / window, mode="valid")[: len(scores)]
    else:
        smoothed = scores

    allowed = flag_rates <= max_flag_rate
    if not allowed.any():
        # Degenerate case (e.g. every probability above the grid): fall back to the
        # strictest threshold rather than silently ignoring the constraint.
        allowed = np.zeros_like(allowed)
        allowed[-1] = True

    masked = np.where(allowed, smoothed, -np.inf)
    best = int(np.argmax(masked))
    threshold = float(candidates[best])
    predictions = (y_prob >= threshold).astype(int)

    return {
        "threshold": threshold,
        "beta": float(beta),
        "max_flag_rate": float(max_flag_rate),
        "flag_rate": float(flag_rates[best]),
        "capacity_constraint_binding": bool(flag_rates[best] >= max_flag_rate - 1e-6),
        "fbeta": float(scores[best]),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def weekwise_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, weeks: np.ndarray, threshold: float
) -> dict[str, dict[str, float]]:
    """Metrics computed separately for each prediction week.

    Args:
        y_true: ``(M,)`` labels, one entry per ``(student, week)`` example.
        y_prob: ``(M,)`` predicted probabilities.
        weeks: ``(M,)`` prediction week of each example.
        threshold: Operating threshold.

    Returns:
        ``{"week_2": {...}, "week_3": {...}, ...}``.
    """
    weeks = np.asarray(weeks, dtype=int)
    report: dict[str, dict[str, float]] = {}
    for week in sorted(set(weeks.tolist())):
        selector = weeks == week
        metrics = classification_metrics(y_true[selector], y_prob[selector], threshold)
        metrics["week"] = int(week)
        report[f"week_{week}"] = metrics
    return report


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap confidence intervals for the headline metrics.

    Resampling happens at the **student** level, not the row level: a student
    contributes one example per prediction week and those examples share a label,
    so resampling rows would treat correlated observations as independent and
    report intervals that are far too narrow.

    This matters here. A test split of ~80 students is small, and point estimates
    move by several percentage points between runs. Publishing an interval is the
    difference between "AUC is 0.92" and "AUC is 0.92, and here is how much of
    that is luck".

    Args:
        y_true: ``(M,)`` labels.
        y_prob: ``(M,)`` predicted probabilities.
        groups: ``(M,)`` student identifier per row (the resampling unit).
        threshold: Operating threshold.
        n_boot: Bootstrap replicates.
        seed: RNG seed.
        alpha: 1 - confidence level (0.05 -> 95% interval).

    Returns:
        ``{metric: {"lower", "upper", "point"}}``.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = np.asarray(groups)

    unique_groups = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    rng = np.random.default_rng(seed)

    collected: dict[str, list[float]] = {"auc_roc": [], "f1_score": [], "precision": [], "recall": []}
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        index = np.concatenate([rows_by_group[g] for g in sampled])
        labels, probabilities = y_true[index], y_prob[index]
        if len(np.unique(labels)) < 2:
            continue
        predictions = (probabilities >= threshold).astype(int)
        collected["auc_roc"].append(float(roc_auc_score(labels, probabilities)))
        collected["f1_score"].append(float(f1_score(labels, predictions, zero_division=0)))
        collected["precision"].append(float(precision_score(labels, predictions, zero_division=0)))
        collected["recall"].append(float(recall_score(labels, predictions, zero_division=0)))

    point = classification_metrics(y_true, y_prob, threshold)
    return {
        name: {
            "point": float(point[name]),
            "lower": float(np.percentile(values, 100 * alpha / 2)) if values else float("nan"),
            "upper": float(np.percentile(values, 100 * (1 - alpha / 2))) if values else float("nan"),
        }
        for name, values in collected.items()
    }


def earliest_reliable_week(
    weekwise: dict[str, dict[str, float]], min_f1: float
) -> int | None:
    """First prediction week whose F1 reaches ``min_f1``.

    A practical framing of "how early can this actually be used": the answer is
    a week number, not an average.
    """
    ordered = sorted(weekwise.values(), key=lambda m: m["week"])
    for metrics in ordered:
        if metrics["f1_score"] >= min_f1:
            return int(metrics["week"])
    return None
