"""Loads model, data and artifacts once, and answers the API's questions.

Keeping this behind one object means the route handlers stay thin, the model is
loaded exactly once at startup, and the tests can build a repository directly
without going through HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schemas import FEATURE_SPECS
from src.features.build_features import load_processed
from src.models.explain import RESPONSIBLE_AI_NOTE, explain_student
from src.models.predict import HATFPredictor, PredictionResult
from src.utils.config import AppConfig, abs_path, load_config
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


class StudentNotFoundError(KeyError):
    """Raised when a requested student is not in the cohort."""


class ArtifactMissingError(FileNotFoundError):
    """Raised when a report is requested before training has produced it."""


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class HATFRepository:
    """Single entry point for everything the API serves."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.dataset = load_processed(config)
        self.predictor = HATFPredictor.load(config, dataset=self.dataset)

        self._metrics_dir = abs_path(config.paths.metrics_dir)
        self._fairness_dir = abs_path(config.paths.fairness_dir)
        self._model_dir = abs_path(config.paths.model_dir)

        self._context = self._build_context_frame()
        self._cohort_cached: pd.DataFrame | None = None
        LOGGER.info(
            "Repository ready: %d students, weeks %d-%d, threshold %.3f",
            len(self.dataset.student_ids),
            self.predictor.min_week,
            self.predictor.num_weeks,
            self.predictor.decision_threshold,
        )

    # -- construction --------------------------------------------------------

    @classmethod
    def create(cls, config_name: str = "demo.yaml") -> "HATFRepository":
        return cls(load_config(config_name))

    def _build_context_frame(self) -> pd.DataFrame:
        """Static attributes for every student, indexed by ``student_id``."""
        columns = self.dataset.metadata["static_columns"]
        vocabs = self.dataset.metadata["static_vocabs"]
        split_names = {0: "train", 1: "val", 2: "test"}

        frame = pd.DataFrame({"student_id": self.dataset.student_ids})
        for idx, column in enumerate(columns):
            vocab = vocabs[column]
            frame[column] = [vocab[int(code)] for code in self.dataset.static[:, idx]]
        frame["split"] = [split_names[int(code)] for code in self.dataset.split]
        frame["final_dropout"] = self.dataset.y
        return frame.set_index("student_id")

    # -- basic facts ---------------------------------------------------------

    @property
    def student_ids(self) -> list[str]:
        return self.dataset.student_ids

    @property
    def demo_student_ids(self) -> list[str]:
        return list(self.dataset.metadata.get("demo_student_ids", []))

    def require_student(self, student_id: str) -> str:
        """Return ``student_id`` or raise :class:`StudentNotFoundError`."""
        if not self.predictor.has_student(student_id):
            raise StudentNotFoundError(student_id)
        return student_id

    def artifacts_available(self) -> dict[str, bool]:
        """Which generated reports are currently on disk."""
        return {
            "overall_metrics": (self._metrics_dir / "overall_metrics.json").exists(),
            "weekwise_metrics": (self._metrics_dir / "weekwise_metrics.json").exists(),
            "uncertainty_metrics": (self._metrics_dir / "uncertainty_metrics.json").exists(),
            "training_metadata": (self._metrics_dir / "training_metadata.json").exists(),
            "fairness_report": (self._fairness_dir / "fairness_report.json").exists(),
            "model_card": (self._model_dir / "model_card.json").exists(),
            "baseline_comparison": (self._metrics_dir / "baseline_comparison.json").exists(),
            "cohort_cache": self._cohort_cache_path().exists(),
        }

    # -- predictions ---------------------------------------------------------

    def predict(self, student_id: str, week: int, mc_samples: int | None = None) -> PredictionResult:
        self.require_student(student_id)
        return self.predictor.predict_one(student_id, week, mc_samples=mc_samples)

    def batch_predict(
        self, student_ids: list[str], week: int, mc_samples: int | None = None
    ) -> list[PredictionResult]:
        unknown = [sid for sid in student_ids if not self.predictor.has_student(sid)]
        if unknown:
            raise StudentNotFoundError(", ".join(unknown[:10]))
        return self.predictor.predict(student_ids, week, mc_samples=mc_samples)

    def trajectory(self, student_id: str) -> list[PredictionResult]:
        self.require_student(student_id)
        return self.predictor.trajectory(student_id)

    def explanation(self, student_id: str, week: int) -> dict[str, object]:
        self.require_student(student_id)
        return explain_student(self.predictor, student_id, week)

    def student_context(self, student_id: str) -> dict[str, object]:
        self.require_student(student_id)
        return self.predictor.student_context(student_id)

    # -- cohort --------------------------------------------------------------

    def _cohort_cache_path(self) -> Path:
        return abs_path(self.config.paths.predictions_dir) / "cohort_predictions.parquet"

    def _cohort_frame(self) -> pd.DataFrame:
        """Cohort predictions for every student and week, computed once per process.

        Prefers the cache written by ``python -m src.models.predict``; falls back
        to computing them live so the API is never dead in the water.
        """
        if self._cohort_cached is not None:
            return self._cohort_cached

        path = self._cohort_cache_path()
        if path.exists():
            frame = pd.read_parquet(path)
            LOGGER.info("Loaded cohort prediction cache (%d rows)", len(frame))
        else:
            LOGGER.warning("No cohort cache found - computing predictions live (slower).")
            frame, _, _, _ = self.predictor.cohort_predictions()

        self._cohort_cached = frame.merge(
            self._context.drop(columns=["split", "final_dropout"], errors="ignore"),
            on="student_id",
            how="left",
        )
        return self._cohort_cached

    def cohort(self, week: int, risk_levels: list[str] | None = None) -> pd.DataFrame:
        """Cohort table at one week, optionally filtered by risk band."""
        frame = self._cohort_frame()
        selected = frame[frame["week"] == int(week)].copy()
        if selected.empty:
            raise ValueError(
                f"No predictions for week {week}. Valid weeks: "
                f"{self.predictor.min_week}-{self.predictor.num_weeks}."
            )
        if risk_levels:
            selected = selected[selected["risk_level"].isin(risk_levels)]
        return selected.sort_values("risk_probability", ascending=False)

    def cohort_summary(self, week: int) -> dict[str, float | int]:
        """Headline cohort numbers for the overview page."""
        frame = self.cohort(week)
        counts = frame["risk_level"].value_counts()
        return {
            "week": int(week),
            "total_students": int(len(frame)),
            "average_risk": float(frame["risk_probability"].mean()),
            "high_risk_count": int(counts.get("high", 0)),
            "medium_risk_count": int(counts.get("medium", 0)),
            "low_risk_count": int(counts.get("low", 0)),
            "review_count": int(frame["requires_human_review"].sum()),
            "decision_threshold": float(self.predictor.decision_threshold),
        }

    def student_timeline(self, student_id: str) -> dict[str, object]:
        """The raw weekly numbers for one student, in real units.

        This is what the model is handed, before any scaling - so a reader can see
        "12 logins, 2 assignments, 0 forum posts" rather than a standardised value
        that means nothing on its own. Used by the guided walkthrough.
        """
        self.require_student(student_id)
        row = self.dataset.index_of(student_id)

        names = self.dataset.feature_names
        groups = self.dataset.metadata["feature_groups"]
        cohort_mean = np.asarray(self.dataset.metadata["cohort_week_mean"], dtype=float)
        raw = self.dataset.x_raw[row]

        specs = {spec.name: spec for spec in FEATURE_SPECS}
        features = []
        for idx, name in enumerate(names):
            spec = specs[name]
            features.append(
                {
                    "feature": name,
                    "label": spec.label,
                    "group": groups[name],
                    "unit": spec.unit,
                    "derived": spec.derived,
                    "higher_is_better": spec.risk_direction < 0,
                    "weekly_values": [round(float(v), 2) for v in raw[:, idx]],
                    "cohort_weekly_average": [round(float(v), 2) for v in cohort_mean[:, idx]],
                }
            )

        return {
            "student_id": student_id,
            "weeks": list(range(1, self.dataset.num_weeks + 1)),
            "features": features,
            "context": self.predictor.student_context(student_id),
        }

    def attention_matrix(self, student_id: str, week: int) -> np.ndarray:
        self.require_student(student_id)
        return self.predictor.attention_weights(student_id, week)

    # -- reports -------------------------------------------------------------

    def _load_artifact(self, path: Path, name: str) -> dict:
        if not path.exists():
            raise ArtifactMissingError(
                f"{name} has not been generated yet. Run "
                f"`python -m src.models.train --config {self.config.profile}.yaml` first."
            )
        return _read_json(path)

    def baseline_comparison(self) -> dict[str, object] | None:
        """The paper's Table 2 comparison, if `make baselines` has been run."""
        path = self._metrics_dir / "baseline_comparison.json"
        return _read_json(path) if path.exists() else None

    def metrics(self) -> dict[str, object]:
        """Overall, week-wise and uncertainty metrics in one payload."""
        return {
            "baselines": self.baseline_comparison(),
            "overall": self._load_artifact(self._metrics_dir / "overall_metrics.json", "Metrics"),
            "weekwise": self._load_artifact(self._metrics_dir / "weekwise_metrics.json", "Metrics"),
            "uncertainty": self._load_artifact(
                self._metrics_dir / "uncertainty_metrics.json", "Metrics"
            ),
            "training": self._load_artifact(
                self._metrics_dir / "training_metadata.json", "Metrics"
            ),
        }

    def fairness(self) -> dict[str, object]:
        return self._load_artifact(self._fairness_dir / "fairness_report.json", "Fairness report")

    def model_card(self) -> dict[str, object]:
        return self._load_artifact(self._model_dir / "model_card.json", "Model card")

    def health(self) -> dict[str, object]:
        available = self.artifacts_available()
        return {
            "status": "ok" if available["model_card"] else "degraded",
            "model_loaded": True,
            "profile": self.config.profile,
            "num_students": len(self.dataset.student_ids),
            "num_weeks": self.predictor.num_weeks,
            "min_prediction_week": self.predictor.min_week,
            "decision_threshold": float(self.predictor.decision_threshold),
            "medium_band": float(self.predictor.medium_band),
            "high_band": float(self.predictor.high_band),
            "uncertainty_review_threshold": float(
                self.config.inference.uncertainty_review_threshold
            ),
            "mc_samples": self.config.inference.mc_samples,
            "artifacts_available": available,
        }

    @property
    def responsible_ai_note(self) -> str:
        return RESPONSIBLE_AI_NOTE
