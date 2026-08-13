"""Monte Carlo Dropout uncertainty estimation and calibration diagnostics.

A single sigmoid output tells an advisor *what* the model thinks but not *how
firmly*. Keeping dropout active at inference and sampling the network several
times approximates a Bayesian posterior over the prediction (Gal & Ghahramani,
2016), which is the "Bayesian-style uncertainty" component of HATF.

Everything downstream - the ``requires_human_review`` flag, the confidence band
in the dashboard, the "advisor review recommended" wording in explanations -
derives from the numbers computed here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

from src.models.hatf import enable_mc_dropout

#: The largest standard deviation a probability in [0, 1] can have. Used to map
#: the MC-dropout spread onto an interpretable 0-1 confidence score.
_MAX_PROB_STD = 0.5


@dataclass
class UncertaintyEstimate:
    """Per-prediction uncertainty summary."""

    risk_probability: float
    mean_probability: float
    uncertainty_std: float
    confidence_score: float
    prediction_interval_lower: float
    prediction_interval_upper: float
    requires_human_review: bool
    review_reason: str | None
    mc_samples: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@torch.no_grad()
def mc_dropout_forward(
    model: nn.Module,
    x: Tensor,
    mask: Tensor,
    static: Tensor | None = None,
    n_samples: int = 30,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Run ``n_samples`` stochastic forward passes with dropout enabled.

    Args:
        model: A trained :class:`~src.models.hatf.HATFModel`.
        x: ``(B, T, F)`` truncated features.
        mask: ``(B, T)`` observation mask.
        static: ``(B, S)`` static codes or ``None``.
        n_samples: Number of MC draws.
        seed: Optional seed making the sampling reproducible.

    Returns:
        Dict with ``probabilities`` ``(S, B)``, ``attention`` ``(B, T)``
        (averaged over draws) and ``deterministic`` ``(B,)`` - the ordinary
        dropout-off prediction, kept for reference.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")

    if seed is not None:
        torch.manual_seed(seed)

    # Deterministic pass first: this is the point estimate a non-Bayesian model
    # would have produced, and it is what the explanation layer perturbs.
    model.eval()
    deterministic = model(x, mask, static).probability.cpu().numpy()

    enable_mc_dropout(model)
    samples = np.empty((n_samples, x.shape[0]), dtype=np.float64)
    attention_sum = np.zeros((x.shape[0], x.shape[1]), dtype=np.float64)
    for i in range(n_samples):
        output = model(x, mask, static)
        samples[i] = output.probability.cpu().numpy()
        attention_sum += output.attention.cpu().numpy()
    model.eval()

    return {
        "probabilities": samples,
        "attention": attention_sum / n_samples,
        "deterministic": deterministic,
    }


def confidence_from_std(std: np.ndarray | float) -> np.ndarray | float:
    """Map an MC-dropout standard deviation onto a 0-1 confidence score.

    ``confidence = 1 - std / 0.5`` clipped to ``[0, 1]``. The denominator is the
    theoretical maximum spread of a probability, so a score of 1.0 means every
    stochastic pass agreed and 0.0 means maximal disagreement.
    """
    return np.clip(1.0 - np.asarray(std) / _MAX_PROB_STD, 0.0, 1.0)


def summarise_samples(
    samples: np.ndarray,
    decision_threshold: float,
    uncertainty_review_threshold: float,
    borderline_review_band: float,
) -> list[UncertaintyEstimate]:
    """Collapse ``(S, B)`` MC draws into per-student uncertainty summaries.

    A prediction is escalated for human review when either the stochastic passes
    disagree materially, or the mean risk sits so close to the decision threshold
    that the flag could flip either way. Both cases mean the same thing to an
    advisor: the model should not be the deciding voice here.
    """
    if samples.ndim != 2:
        raise ValueError(f"expected (n_samples, batch) array, got shape {samples.shape}")

    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    lower = np.percentile(samples, 2.5, axis=0)
    upper = np.percentile(samples, 97.5, axis=0)
    confidence = np.asarray(confidence_from_std(std))

    estimates: list[UncertaintyEstimate] = []
    for i in range(samples.shape[1]):
        reason: str | None = None
        if std[i] > uncertainty_review_threshold:
            reason = "high model uncertainty across stochastic passes"
        elif abs(mean[i] - decision_threshold) <= borderline_review_band:
            reason = "risk score sits close to the decision threshold"

        estimates.append(
            UncertaintyEstimate(
                risk_probability=float(mean[i]),
                mean_probability=float(mean[i]),
                uncertainty_std=float(std[i]),
                confidence_score=float(confidence[i]),
                prediction_interval_lower=float(lower[i]),
                prediction_interval_upper=float(upper[i]),
                requires_human_review=reason is not None,
                review_reason=reason,
                mc_samples=int(samples.shape[0]),
            )
        )
    return estimates


def uncertainty_level(std: float, review_threshold: float) -> str:
    """Bucket an uncertainty standard deviation into low / moderate / high."""
    if std <= 0.5 * review_threshold:
        return "low"
    if std <= review_threshold:
        return "moderate"
    return "high"


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Expected Calibration Error over equal-width confidence bins.

    Measures the average gap between predicted confidence and observed accuracy.
    0.0 is perfect; anything above ~0.10 means the probabilities should not be
    read as literal likelihoods.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(probabilities) == 0:
        return float("nan")

    predictions = (probabilities >= 0.5).astype(int)
    confidences = np.where(predictions == 1, probabilities, 1.0 - probabilities)
    correct = (predictions == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > low) & (confidences <= high)
        if not in_bin.any():
            continue
        weight = in_bin.mean()
        ece += weight * abs(correct[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)


def confidence_buckets(
    confidence: np.ndarray, probabilities: np.ndarray, labels: np.ndarray, decision_threshold: float
) -> list[dict[str, float | int | str]]:
    """Observed accuracy within MC-confidence bands.

    If the uncertainty estimate is doing its job, accuracy should rise with
    confidence. The dashboard plots this directly.
    """
    confidence = np.asarray(confidence, dtype=float)
    predictions = (np.asarray(probabilities, dtype=float) >= decision_threshold).astype(int)
    labels = np.asarray(labels, dtype=int)

    bands = [(0.0, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.0001)]
    buckets: list[dict[str, float | int | str]] = []
    for low, high in bands:
        in_band = (confidence >= low) & (confidence < high)
        count = int(in_band.sum())
        buckets.append(
            {
                "bucket": f"{low:.2f}-{min(high, 1.0):.2f}",
                "count": count,
                "mean_confidence": float(confidence[in_band].mean()) if count else float("nan"),
                "observed_accuracy": float((predictions[in_band] == labels[in_band]).mean())
                if count
                else float("nan"),
            }
        )
    return buckets


def uncertainty_report(
    samples: np.ndarray,
    labels: np.ndarray,
    decision_threshold: float,
    uncertainty_review_threshold: float,
    borderline_review_band: float = 0.0,
) -> dict[str, object]:
    """Aggregate uncertainty metrics over a whole evaluation set."""
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    confidence = np.asarray(confidence_from_std(std))

    high_uncertainty = std > uncertainty_review_threshold
    borderline = np.abs(mean - decision_threshold) <= borderline_review_band
    combined = high_uncertainty | borderline

    return {
        "mc_samples": int(samples.shape[0]),
        "mean_confidence": float(confidence.mean()),
        "mean_uncertainty_std": float(std.mean()),
        "median_uncertainty_std": float(np.median(std)),
        "max_uncertainty_std": float(std.max()),
        "uncertainty_review_threshold": float(uncertainty_review_threshold),
        "borderline_review_band": float(borderline_review_band),
        # The system escalates on either criterion, so the headline rate is the
        # union - reporting only the uncertainty arm understates how often a human
        # is actually asked to look.
        "share_flagged_for_review": float(combined.mean()),
        "share_flagged_high_uncertainty": float(high_uncertainty.mean()),
        "share_flagged_borderline": float(borderline.mean()),
        "expected_calibration_error": expected_calibration_error(mean, labels),
        "confidence_buckets": confidence_buckets(confidence, mean, labels, decision_threshold),
        "uncertainty_by_outcome": {
            "dropout": float(std[labels == 1].mean()) if (labels == 1).any() else float("nan"),
            "retained": float(std[labels == 0].mean()) if (labels == 0).any() else float("nan"),
        },
    }
