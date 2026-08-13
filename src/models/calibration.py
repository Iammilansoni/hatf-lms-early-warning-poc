"""Probability calibration.

The model is trained with a positive-class weight, because dropout is the
minority class and an unweighted model is happy to predict "retained" for
everyone. That weighting buys recall at the cost of the probability scale: the
raw sigmoid output is a *ranking* score, systematically higher than the real
likelihood, so a raw 0.60 does not mean "60% likely".

That matters here more than in a typical classifier, because this system shows
the number to an educator and asks them to act on it. A risk score has to mean
what it says.

Platt scaling fixes it with two parameters fitted on the **validation** split::

    calibrated = sigmoid(slope * logit(raw) + intercept)

Being monotonic, it leaves ROC-AUC and the ranking untouched, and only moves the
numbers onto an honest scale - measured before and after by Expected Calibration
Error in ``artifacts/metrics/uncertainty_metrics.json``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


def _logit(probabilities: np.ndarray) -> np.ndarray:
    """Numerically safe logit."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class PlattCalibrator:
    """Two-parameter probability calibrator.

    Attributes:
        slope: Multiplier applied in logit space.
        intercept: Offset applied in logit space.
    """

    slope: float
    intercept: float

    @classmethod
    def fit(cls, probabilities: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        """Fit on held-out probabilities and their true labels."""
        features = _logit(probabilities).reshape(-1, 1)
        targets = np.asarray(labels, dtype=int)

        if len(np.unique(targets)) < 2:
            # Nothing to learn from a single-class split; stay honest and do nothing.
            return cls(slope=1.0, intercept=0.0)

        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(features, targets)
        return cls(slope=float(model.coef_[0][0]), intercept=float(model.intercept_[0]))

    @classmethod
    def identity(cls) -> "PlattCalibrator":
        """A calibrator that changes nothing (used when calibration is disabled)."""
        return cls(slope=1.0, intercept=0.0)

    def __call__(self, probabilities: np.ndarray) -> np.ndarray:
        """Apply calibration. Works elementwise on any array shape."""
        transformed = self.slope * _logit(probabilities) + self.intercept
        return 1.0 / (1.0 + np.exp(-transformed))

    @property
    def is_identity(self) -> bool:
        return abs(self.slope - 1.0) < 1e-9 and abs(self.intercept) < 1e-9

    def to_dict(self) -> dict[str, float]:
        return {"slope": self.slope, "intercept": self.intercept}

    @classmethod
    def from_dict(cls, payload: dict[str, float] | None) -> "PlattCalibrator":
        if not payload:
            return cls.identity()
        return cls(slope=float(payload["slope"]), intercept=float(payload["intercept"]))
