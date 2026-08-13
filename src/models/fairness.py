"""Fairness measurement and the in-batch fairness regulariser.

Two things happen in this module, and it is worth being precise about which is
which because they are often conflated:

* **Evaluation** (:func:`fairness_report`) - measures demographic parity,
  equalised-odds gaps and per-group performance on held-out predictions. This is
  always computed and always reported, including when the numbers are unflattering.
* **Fairness-aware training** (:func:`batch_demographic_parity_penalty`) - a
  differentiable in-batch penalty on the spread of *mean predicted risk* across
  groups, added to the loss with weight ``training.fairness_lambda``.

The regulariser is a practical approximation, not the full constrained
optimisation of the fairness literature: it only sees the groups present in a
mini-batch, and it targets demographic parity rather than equalised odds. That
trade-off, and its measured effect, are documented in ``docs/LIMITATIONS.md`` and
reproducible via ``scripts/run_fairness_ablation.py``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Division that returns NaN instead of raising when the group is empty."""
    return float(numerator / denominator) if denominator > 0 else float("nan")


def group_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Per-group confusion counts and the rates derived from them."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = float(((y_pred == 1) & (y_true == 1)).sum())
    fp = float(((y_pred == 1) & (y_true == 0)).sum())
    fn = float(((y_pred == 0) & (y_true == 1)).sum())
    tn = float(((y_pred == 0) & (y_true == 0)).sum())

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
        else float("nan")
    )

    return {
        "n": int(len(y_true)),
        "base_rate": _safe_ratio(float((y_true == 1).sum()), float(len(y_true))),
        "positive_prediction_rate": _safe_ratio(float((y_pred == 1).sum()), float(len(y_pred))),
        "true_positive_rate": recall,
        "false_positive_rate": _safe_ratio(fp, fp + tn),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": _safe_ratio(tp + tn, tp + tn + fp + fn),
    }


def _spread(values: list[float]) -> float:
    """Max minus min over the finite values, or NaN when fewer than two exist."""
    finite = [v for v in values if np.isfinite(v)]
    if len(finite) < 2:
        return float("nan")
    return float(max(finite) - min(finite))


def _ratio_spread(values: list[float]) -> float:
    """Min/max ratio (the "80% rule" style statistic), or NaN."""
    finite = [v for v in values if np.isfinite(v)]
    if len(finite) < 2 or max(finite) <= 0:
        return float("nan")
    return float(min(finite) / max(finite))


def attribute_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    min_group_size: int,
) -> dict[str, object]:
    """Fairness metrics for one sensitive attribute.

    Args:
        y_true: ``(N,)`` true labels.
        y_pred: ``(N,)`` binary predictions at the operating threshold.
        groups: ``(N,)`` group label per row.
        min_group_size: Below this, a group is reported but marked unreliable and
            excluded from the headline gap statistics.

    Returns:
        Per-group metrics plus attribute-level parity and equalised-odds gaps.
    """
    groups = np.asarray(groups)
    per_group: dict[str, dict[str, float]] = {}
    for value in sorted(set(groups.tolist())):
        selector = groups == value
        metrics = group_confusion(y_true[selector], y_pred[selector])
        metrics["reliable"] = bool(metrics["n"] >= min_group_size)
        per_group[str(value)] = metrics

    reliable = {k: v for k, v in per_group.items() if v["reliable"]}
    source = reliable if len(reliable) >= 2 else per_group

    positive_rates = [m["positive_prediction_rate"] for m in source.values()]
    tprs = [m["true_positive_rate"] for m in source.values()]
    fprs = [m["false_positive_rate"] for m in source.values()]

    tpr_gap = _spread(tprs)
    fpr_gap = _spread(fprs)
    equalized_odds = (
        float(max(g for g in (tpr_gap, fpr_gap) if np.isfinite(g)))
        if np.isfinite(tpr_gap) or np.isfinite(fpr_gap)
        else float("nan")
    )

    # The paper reports an equalised-odds *ratio* (values near 1.0 are good),
    # whereas differences are near 0.0 when good. Both are reported so the two
    # sets of numbers can be read against each other. Following the common
    # convention, the ratio is the worse of the TPR and FPR min/max ratios.
    tpr_ratio = _ratio_spread(tprs)
    fpr_ratio = _ratio_spread(fprs)
    finite_ratios = [r for r in (tpr_ratio, fpr_ratio) if np.isfinite(r)]
    equalized_odds_ratio = float(min(finite_ratios)) if finite_ratios else float("nan")

    return {
        "groups": per_group,
        "n_groups": len(per_group),
        "n_reliable_groups": len(reliable),
        "gaps_computed_over": "reliable groups only" if source is reliable else "all groups",
        "demographic_parity_difference": _spread(positive_rates),
        "demographic_parity_ratio": _ratio_spread(positive_rates),
        "equalized_odds_tpr_difference": tpr_gap,
        "equalized_odds_fpr_difference": fpr_gap,
        "equalized_odds_difference": equalized_odds,
        "equalized_odds_tpr_ratio": tpr_ratio,
        "equalized_odds_fpr_ratio": fpr_ratio,
        "equalized_odds_ratio": equalized_odds_ratio,
    }


def fairness_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive: dict[str, np.ndarray],
    decision_threshold: float,
    min_group_size: int,
    context: dict[str, object] | None = None,
    individual: dict[str, object] | None = None,
) -> dict[str, object]:
    """Full fairness report across every sensitive attribute.

    Args:
        y_true: ``(N,)`` true labels.
        y_prob: ``(N,)`` predicted risk probabilities.
        sensitive: Attribute name -> ``(N,)`` group labels.
        decision_threshold: Probability above which a student is flagged.
        min_group_size: Reliability cut-off for group-level statistics.
        context: Extra provenance recorded verbatim in the report.

    Returns:
        A JSON-serialisable report.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= decision_threshold).astype(int)

    attributes = {
        name: attribute_report(y_true, y_pred, np.asarray(values), min_group_size)
        for name, values in sensitive.items()
    }

    worst_dp = max(
        (a["demographic_parity_difference"] for a in attributes.values() if np.isfinite(a["demographic_parity_difference"])),
        default=float("nan"),
    )
    worst_eo = max(
        (a["equalized_odds_difference"] for a in attributes.values() if np.isfinite(a["equalized_odds_difference"])),
        default=float("nan"),
    )

    return {
        "decision_threshold": float(decision_threshold),
        "min_group_size": int(min_group_size),
        "n_evaluated": int(len(y_true)),
        "overall_positive_prediction_rate": float(y_pred.mean()),
        "overall_base_rate": float(y_true.mean()),
        "attributes": attributes,
        # The paper's third fairness criterion, alongside demographic parity and
        # equalised odds: similar students should be treated similarly.
        "individual_fairness": individual or {},
        "summary": {
            "worst_demographic_parity_difference": worst_dp,
            "worst_equalized_odds_difference": worst_eo,
            "worst_equalized_odds_ratio": min(
                (
                    a["equalized_odds_ratio"]
                    for a in attributes.values()
                    if np.isfinite(a["equalized_odds_ratio"])
                ),
                default=float("nan"),
            ),
            "attribute_with_largest_parity_gap": max(
                attributes,
                key=lambda k: (
                    attributes[k]["demographic_parity_difference"]
                    if np.isfinite(attributes[k]["demographic_parity_difference"])
                    else -1.0
                ),
            )
            if attributes
            else None,
        },
        "interpretation_note": (
            "Differences are absolute gaps between the best and worst reliable group. "
            "A non-zero gap is not automatically evidence of harm: the synthetic cohort "
            "encodes real base-rate differences by design. Read these numbers alongside "
            "the per-group base rates, and treat any group below min_group_size as "
            "statistically unreliable."
        ),
        "context": context or {},
    }


# ---------------------------------------------------------------------------
# Individual fairness
# ---------------------------------------------------------------------------


def individual_fairness_consistency(
    features: np.ndarray, predictions: np.ndarray, n_neighbours: int = 5
) -> dict[str, float]:
    """"Similar students receive similar predictions", measured rather than asserted.

    This is the consistency metric of Zemel et al. (2013): for each student, find
    their ``k`` nearest neighbours in behaviour space and measure how far their
    prediction sits from the neighbours' average. Scores near 1.0 mean the model
    treats behaviourally similar students alike.

    Neighbours are found using the **behavioural features only** - the sensitive
    attributes are not part of the distance, so two students who behave the same
    but differ in demographics are neighbours by construction, which is exactly
    the comparison the individual-fairness criterion asks about.

    Args:
        features: ``(N, D)`` flattened behavioural features per student.
        predictions: ``(N,)`` predicted risk probabilities.
        n_neighbours: How many neighbours to compare against.

    Returns:
        Consistency score plus the raw mean deviation it derives from.
    """
    from sklearn.neighbors import NearestNeighbors

    features = np.asarray(features, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    n_samples = len(predictions)

    if n_samples <= n_neighbours + 1:
        return {"consistency": float("nan"), "mean_neighbour_deviation": float("nan"), "k": n_neighbours}

    # +1 because the first neighbour returned is always the point itself.
    finder = NearestNeighbors(n_neighbors=n_neighbours + 1).fit(features)
    _, indices = finder.kneighbors(features)

    neighbour_means = predictions[indices[:, 1:]].mean(axis=1)
    deviation = float(np.abs(predictions - neighbour_means).mean())

    return {
        "consistency": float(1.0 - deviation),
        "mean_neighbour_deviation": deviation,
        "k": n_neighbours,
    }


def counterfactual_invariance(
    predict_fn, static: np.ndarray, sensitive_columns: list[int], vocab_sizes: list[int]
) -> dict[str, float]:
    """Does rewriting a student's sensitive attribute change their score?

    Individual fairness in its strictest form: the *same* student, with one
    demographic field rewritten, must receive the same prediction. Here it should
    be exactly zero because sensitive attributes are not model inputs at all -
    but "should be" is a claim, and this measures it instead.

    Args:
        predict_fn: Callable taking ``(static)`` and returning ``(N,)`` probabilities.
        static: ``(N, S)`` static category codes.
        sensitive_columns: Column indices to rewrite.
        vocab_sizes: Vocabulary size for each column in ``static``.

    Returns:
        Maximum and mean absolute change in predicted risk across all rewrites.
    """
    baseline = predict_fn(static)
    max_change, total_change, comparisons = 0.0, 0.0, 0

    for column in sensitive_columns:
        for value in range(vocab_sizes[column]):
            altered = static.copy()
            altered[:, column] = value
            changed = np.abs(predict_fn(altered) - baseline)
            max_change = max(max_change, float(changed.max()))
            total_change += float(changed.sum())
            comparisons += len(changed)

    return {
        "max_prediction_change": max_change,
        "mean_prediction_change": total_change / max(comparisons, 1),
        "satisfied": bool(max_change < 1e-6),
        "note": (
            "Zero by construction when sensitive attributes are excluded from model "
            "inputs. Measured rather than assumed, so the exclusion is verified end to end."
        ),
    }


# ---------------------------------------------------------------------------
# Fairness-aware training
# ---------------------------------------------------------------------------


def batch_demographic_parity_penalty(
    probabilities: Tensor, group_codes: Tensor, min_group_count: int = 4
) -> Tensor:
    """Differentiable in-batch demographic-parity penalty.

    For every sensitive attribute, take the mean predicted risk of each group
    that is sufficiently represented in the mini-batch and penalise the spread
    (max minus min) between them. Averaging over attributes keeps the term on a
    comparable scale to the BCE loss regardless of how many attributes there are.

    Args:
        probabilities: ``(B,)`` predicted probabilities (post-sigmoid).
        group_codes: ``(B, K)`` integer group codes, one column per attribute.
        min_group_count: Groups with fewer rows than this in the batch are
            skipped - their batch mean would be pure noise.

    Returns:
        A scalar tensor. Zero when no attribute has two usable groups.
    """
    if group_codes.ndim != 2:
        raise ValueError(f"expected (B, K) group codes, got shape {tuple(group_codes.shape)}")

    penalties: list[Tensor] = []
    for column in range(group_codes.shape[1]):
        codes = group_codes[:, column]
        means: list[Tensor] = []
        for code in torch.unique(codes):
            selector = codes == code
            if int(selector.sum()) >= min_group_count:
                means.append(probabilities[selector].mean())
        if len(means) >= 2:
            stacked = torch.stack(means)
            # max - min is piecewise linear; autograd uses its subgradient, which
            # is stable in practice at this loss weight.
            penalties.append(stacked.max() - stacked.min())

    if not penalties:
        return probabilities.sum() * 0.0  # keeps the graph connected, contributes nothing
    return torch.stack(penalties).mean()
