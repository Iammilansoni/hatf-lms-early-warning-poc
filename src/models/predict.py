"""Inference: batched MC-dropout prediction, trajectories and the cohort cache.

Three layers, smallest first:

* :func:`run_inference` - stateless batched inference over ``(student, week)``
  pairs. Used by training-time evaluation and by everything above.
* :class:`HATFPredictor` - loads a checkpoint plus the processed dataset and
  answers product-level questions ("risk for this student at week 5",
  "trajectory", "cohort table"). This is what the API serves.
* :func:`precompute_cohort` - writes every ``(student, week)`` prediction to
  ``artifacts/predictions`` so the dashboard opens instantly.

Run from the project root::

    python -m src.models.predict --config demo.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.build_features import ProcessedDataset, load_processed
from src.features.sequence_utils import truncate_sequences
from src.models.calibration import PlattCalibrator
from src.models.hatf import HATFModel, build_model
from src.models.uncertainty import (
    UncertaintyEstimate,
    mc_dropout_forward,
    summarise_samples,
    uncertainty_level,
)
from src.utils.config import AppConfig, abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)

CHECKPOINT_NAME = "model.pt"


# ---------------------------------------------------------------------------
# Stateless batched inference
# ---------------------------------------------------------------------------


def run_inference(
    model: HATFModel,
    x: np.ndarray,
    static: np.ndarray,
    rows: np.ndarray,
    weeks: np.ndarray,
    mc_samples: int,
    batch_size: int = 256,
    seed: int | None = None,
    calibrator: PlattCalibrator | None = None,
) -> dict[str, np.ndarray]:
    """Predict for arbitrary ``(student row, prediction week)`` pairs.

    Args:
        model: Trained HATF model.
        x: ``(N, T, F)`` scaled features for the full dataset.
        static: ``(N, S)`` static codes.
        rows: ``(M,)`` dataset row index of each example.
        weeks: ``(M,)`` prediction week of each example (1-indexed).
        mc_samples: MC-dropout passes per example.
        batch_size: Examples per forward batch.
        seed: Seed for reproducible dropout masks.
        calibrator: Applied to every MC draw before they are summarised, so the
            uncertainty band lives on the same calibrated scale as the mean.

    Returns:
        Arrays keyed ``probability``, ``deterministic``, ``uncertainty_std``,
        ``confidence``, ``lower``, ``upper``, ``attention`` ``(M, T)`` and
        ``samples`` ``(mc_samples, M)``.
    """
    rows = np.asarray(rows, dtype=np.int64)
    weeks = np.asarray(weeks, dtype=np.int64)
    total = len(rows)
    num_weeks = x.shape[1]

    samples = np.empty((mc_samples, total), dtype=np.float64)
    deterministic = np.empty(total, dtype=np.float64)
    attention = np.zeros((total, num_weeks), dtype=np.float64)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_rows, batch_weeks = rows[start:end], weeks[start:end]

        x_truncated, mask = truncate_sequences(x[batch_rows], batch_weeks)
        outputs = mc_dropout_forward(
            model,
            torch.from_numpy(x_truncated),
            torch.from_numpy(mask),
            torch.from_numpy(static[batch_rows]),
            n_samples=mc_samples,
            seed=None if seed is None else seed + start,
        )
        samples[:, start:end] = outputs["probabilities"]
        deterministic[start:end] = outputs["deterministic"]
        attention[start:end] = outputs["attention"]

    if calibrator is not None and not calibrator.is_identity:
        samples = calibrator(samples)
        deterministic = calibrator(deterministic)

    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    return {
        "probability": mean,
        "deterministic": deterministic,
        "uncertainty_std": std,
        "confidence": np.clip(1.0 - std / 0.5, 0.0, 1.0),
        "lower": np.percentile(samples, 2.5, axis=0),
        "upper": np.percentile(samples, 97.5, axis=0),
        "attention": attention,
        "samples": samples,
        "rows": rows,
        "weeks": weeks,
    }


# ---------------------------------------------------------------------------
# Product-level predictor
# ---------------------------------------------------------------------------


@dataclass
class PredictionResult:
    """One student's risk assessment at one week."""

    student_id: str
    week: int
    risk_probability: float
    risk_level: str
    confidence_score: float
    uncertainty_std: float
    uncertainty_level: str
    prediction_interval_lower: float
    prediction_interval_upper: float
    requires_human_review: bool
    review_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "student_id": self.student_id,
            "week": self.week,
            "risk_probability": round(self.risk_probability, 4),
            "risk_level": self.risk_level,
            "confidence_score": round(self.confidence_score, 4),
            "uncertainty_std": round(self.uncertainty_std, 4),
            "uncertainty_level": self.uncertainty_level,
            "prediction_interval_lower": round(self.prediction_interval_lower, 4),
            "prediction_interval_upper": round(self.prediction_interval_upper, 4),
            "requires_human_review": self.requires_human_review,
            "review_reason": self.review_reason,
        }


class HATFPredictor:
    """Loads a trained checkpoint and serves product-level predictions."""

    def __init__(self, config: AppConfig, dataset: ProcessedDataset, model: HATFModel, checkpoint: dict) -> None:
        self.config = config
        self.dataset = dataset
        self.model = model
        self.checkpoint = checkpoint
        self.calibrator = PlattCalibrator.from_dict(checkpoint.get("calibration"))
        self.model.eval()

    # -- construction --------------------------------------------------------

    @classmethod
    def load(cls, config: AppConfig, dataset: ProcessedDataset | None = None) -> "HATFPredictor":
        """Load the trained model referenced by ``config``."""
        dataset = dataset or load_processed(config)
        path = abs_path(config.paths.model_dir) / CHECKPOINT_NAME
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Run `python -m src.models.train --config <profile>` first."
            )

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(
            num_features=dataset.num_features,
            config=config.model,
            num_weeks=int(checkpoint["num_weeks"]),
            static_cardinalities=list(checkpoint["static_cardinalities"]),
            static_columns=list(checkpoint["static_columns"]),
            sensitive_columns=list(checkpoint["sensitive_columns"]),
        )
        model.load_state_dict(checkpoint["state_dict"])
        LOGGER.info(
            "Loaded HATF checkpoint (%s parameters, trained %s)",
            f"{model.num_parameters:,}",
            checkpoint.get("trained_at", "unknown"),
        )
        return cls(config=config, dataset=dataset, model=model, checkpoint=checkpoint)

    # -- properties ----------------------------------------------------------

    @property
    def decision_threshold(self) -> float:
        """Operating threshold: the F1-tuned one unless configuration overrides it."""
        if self.config.inference.use_tuned_threshold:
            return float(self.checkpoint.get("decision_threshold", self.config.inference.risk_threshold))
        return float(self.config.inference.risk_threshold)

    @property
    def num_weeks(self) -> int:
        return self.dataset.num_weeks

    @property
    def min_week(self) -> int:
        return self.dataset.min_prediction_week

    @property
    def student_ids(self) -> list[str]:
        return self.dataset.student_ids

    @property
    def medium_band(self) -> float:
        """Lower edge of the medium band - the point at which a student is flagged."""
        return self.decision_threshold

    @property
    def high_band(self) -> float:
        """Lower edge of the high band, a configurable margin above the threshold."""
        threshold = self.decision_threshold
        return threshold + (1.0 - threshold) * self.config.inference.high_band_margin

    def risk_level(self, probability: float) -> str:
        """Map a probability onto the low / medium / high presentation band.

        The bands track the operating threshold rather than sitting at fixed
        values, so "medium" always means "this student would be flagged" no
        matter how class weighting has shifted the probability scale.
        """
        if probability >= self.high_band:
            return "high"
        if probability >= self.medium_band:
            return "medium"
        return "low"

    def has_student(self, student_id: str) -> bool:
        return student_id in self.dataset.metadata["student_ids"]

    def _validate_week(self, week: int) -> int:
        if not self.min_week <= week <= self.num_weeks:
            raise ValueError(
                f"week must be between {self.min_week} and {self.num_weeks} (got {week})"
            )
        return int(week)

    # -- prediction ----------------------------------------------------------

    def predict(
        self, student_ids: list[str], week: int, mc_samples: int | None = None
    ) -> list[PredictionResult]:
        """Predict risk for several students at one week."""
        week = self._validate_week(week)
        rows = np.array([self.dataset.index_of(sid) for sid in student_ids], dtype=np.int64)
        weeks = np.full(len(rows), week, dtype=np.int64)

        outputs = run_inference(
            self.model,
            self.dataset.x_scaled,
            self.dataset.static,
            rows,
            weeks,
            mc_samples=mc_samples or self.config.inference.mc_samples,
            seed=self.config.seed,
            calibrator=self.calibrator,
        )
        estimates = summarise_samples(
            outputs["samples"],
            decision_threshold=self.decision_threshold,
            uncertainty_review_threshold=self.config.inference.uncertainty_review_threshold,
            borderline_review_band=self.config.inference.borderline_review_band,
        )
        return [
            self._to_result(sid, week, estimate) for sid, estimate in zip(student_ids, estimates)
        ]

    def predict_one(self, student_id: str, week: int, mc_samples: int | None = None) -> PredictionResult:
        """Predict risk for a single student at one week."""
        return self.predict([student_id], week, mc_samples=mc_samples)[0]

    def trajectory(self, student_id: str, mc_samples: int | None = None) -> list[PredictionResult]:
        """Week-by-week risk from the earliest allowed week to the final week."""
        weeks = np.arange(self.min_week, self.num_weeks + 1, dtype=np.int64)
        row = self.dataset.index_of(student_id)
        rows = np.full(len(weeks), row, dtype=np.int64)

        outputs = run_inference(
            self.model,
            self.dataset.x_scaled,
            self.dataset.static,
            rows,
            weeks,
            mc_samples=mc_samples or self.config.inference.mc_samples,
            seed=self.config.seed,
            calibrator=self.calibrator,
        )
        estimates = summarise_samples(
            outputs["samples"],
            decision_threshold=self.decision_threshold,
            uncertainty_review_threshold=self.config.inference.uncertainty_review_threshold,
            borderline_review_band=self.config.inference.borderline_review_band,
        )
        return [
            self._to_result(student_id, int(week), estimate)
            for week, estimate in zip(weeks, estimates)
        ]

    def attention_weights(self, student_id: str, week: int, mc_samples: int | None = None) -> np.ndarray:
        """Attention over weeks ``1..week``, averaged across MC draws."""
        week = self._validate_week(week)
        row = self.dataset.index_of(student_id)
        outputs = run_inference(
            self.model,
            self.dataset.x_scaled,
            self.dataset.static,
            np.array([row]),
            np.array([week]),
            mc_samples=mc_samples or self.config.inference.mc_samples,
            seed=self.config.seed,
            calibrator=self.calibrator,
        )
        return outputs["attention"][0, :week]

    @torch.no_grad()
    def window_usage(self, student_id: str, week: int) -> list[dict[str, float]]:
        """How much the model leaned on each temporal scale for this student.

        The adaptive-window gate is per student and per week, so this answers
        "did the model read this student through a 1-week lens or a 7-week one?".
        On synthetic data it varies far more than the attention weights do, which
        makes it the more useful of the two interpretability signals here.
        """
        week = self._validate_week(week)
        row = self.dataset.index_of(student_id)

        x_truncated, mask = truncate_sequences(self.dataset.x_scaled[row][None, ...], week)
        self.model.eval()
        output = self.model(
            torch.from_numpy(x_truncated),
            torch.from_numpy(mask),
            torch.from_numpy(self.dataset.static[row][None, ...]),
        )
        if output.window_gates is None:
            return []

        usage = output.mean_window_usage(torch.from_numpy(mask))[0].cpu().numpy()
        kernels = self.config.model.kernel_sizes
        return [
            {
                "scale_weeks": int(k),
                "label": f"{k}-week window",
                "usage": round(float(value), 4),
            }
            for k, value in zip(kernels, usage)
        ]

    def _to_result(self, student_id: str, week: int, estimate: UncertaintyEstimate) -> PredictionResult:
        return PredictionResult(
            student_id=student_id,
            week=week,
            risk_probability=estimate.risk_probability,
            risk_level=self.risk_level(estimate.risk_probability),
            confidence_score=estimate.confidence_score,
            uncertainty_std=estimate.uncertainty_std,
            uncertainty_level=uncertainty_level(
                estimate.uncertainty_std, self.config.inference.uncertainty_review_threshold
            ),
            prediction_interval_lower=estimate.prediction_interval_lower,
            prediction_interval_upper=estimate.prediction_interval_upper,
            requires_human_review=estimate.requires_human_review,
            review_reason=estimate.review_reason,
        )

    # -- cohort --------------------------------------------------------------

    def cohort_predictions(
        self, mc_samples: int | None = None
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Every ``(student, week)`` prediction.

        Returns:
            ``(frame, attention (M, T), rows (M,), weeks (M,))``.
        """
        weeks = np.arange(self.min_week, self.num_weeks + 1, dtype=np.int64)
        n_students = len(self.dataset.student_ids)
        rows = np.repeat(np.arange(n_students, dtype=np.int64), len(weeks))
        week_column = np.tile(weeks, n_students)

        outputs = run_inference(
            self.model,
            self.dataset.x_scaled,
            self.dataset.static,
            rows,
            week_column,
            mc_samples=mc_samples or self.config.inference.mc_samples,
            batch_size=512,
            seed=self.config.seed,
            calibrator=self.calibrator,
        )

        split_names = {0: "train", 1: "val", 2: "test"}
        frame = pd.DataFrame(
            {
                "student_id": [self.dataset.student_ids[r] for r in rows],
                "week": week_column,
                "risk_probability": outputs["probability"],
                "uncertainty_std": outputs["uncertainty_std"],
                "confidence_score": outputs["confidence"],
                "prediction_interval_lower": outputs["lower"],
                "prediction_interval_upper": outputs["upper"],
                "final_dropout": self.dataset.y[rows],
                "split": [split_names[int(self.dataset.split[r])] for r in rows],
            }
        )
        frame["risk_level"] = [self.risk_level(p) for p in frame["risk_probability"]]
        frame["requires_human_review"] = (
            frame["uncertainty_std"] > self.config.inference.uncertainty_review_threshold
        ) | (
            (frame["risk_probability"] - self.decision_threshold).abs()
            <= self.config.inference.borderline_review_band
        )
        return frame, outputs["attention"], rows, week_column

    # -- context for the dashboard ------------------------------------------

    def student_context(self, student_id: str) -> dict[str, object]:
        """Static attributes and split membership for one student."""
        row = self.dataset.index_of(student_id)
        static_columns = self.dataset.metadata["static_columns"]
        vocabs = self.dataset.metadata["static_vocabs"]
        split_names = {0: "train", 1: "val", 2: "test"}
        return {
            "student_id": student_id,
            **{
                column: vocabs[column][int(self.dataset.static[row, idx])]
                for idx, column in enumerate(static_columns)
            },
            "final_dropout": int(self.dataset.y[row]),
            "split": split_names[int(self.dataset.split[row])],
        }


# ---------------------------------------------------------------------------
# Cohort cache
# ---------------------------------------------------------------------------


def precompute_cohort(config: AppConfig) -> Path:
    """Write the full cohort prediction table and attention tensor to disk."""
    config.ensure_dirs()
    predictor = HATFPredictor.load(config)
    frame, attention, rows, weeks = predictor.cohort_predictions()

    out_dir = abs_path(config.paths.predictions_dir)
    frame.to_parquet(out_dir / "cohort_predictions.parquet", index=False)
    np.savez_compressed(
        out_dir / "attention.npz", attention=attention.astype(np.float32), rows=rows, weeks=weeks
    )
    (out_dir / "cohort_metadata.json").write_text(
        json_dumps(
            {
                "profile": config.profile,
                "mc_samples": config.inference.mc_samples,
                "decision_threshold": predictor.decision_threshold,
                "num_students": len(predictor.student_ids),
                "weeks": list(range(predictor.min_week, predictor.num_weeks + 1)),
                "rows": int(len(frame)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("Cached %d cohort predictions in %s", len(frame), out_dir)
    return out_dir / "cohort_predictions.parquet"


def main() -> None:
    """CLI entry point: refresh the cohort prediction cache."""
    parser = argparse.ArgumentParser(description="Precompute cohort risk predictions.")
    parser.add_argument("--config", default="base.yaml", help="Config name or path.")
    args = parser.parse_args()

    config = load_config(args.config)
    precompute_cohort(config)


if __name__ == "__main__":
    main()
