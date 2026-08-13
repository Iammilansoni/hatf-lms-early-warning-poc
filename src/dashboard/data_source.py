"""Dashboard data access.

The dashboard talks to the FastAPI service when it is reachable, which is what
the demo shows: a real client calling a real API. If the API is not running it
transparently falls back to loading the model in-process, so a reviewer who runs
only ``streamlit run src/dashboard/app.py`` still sees a working product.

The active mode is displayed in the sidebar - it is never hidden.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests

DEFAULT_API_URL = os.environ.get("HATF_API_URL", "http://localhost:8000")
DEFAULT_CONFIG = os.environ.get("HATF_CONFIG", "demo.yaml")
REQUEST_TIMEOUT = 30


class DataSourceError(RuntimeError):
    """Raised when neither the API nor the local artifacts can answer a request."""


class DataSource:
    """Uniform access to predictions, explanations and reports."""

    def __init__(self, api_url: str = DEFAULT_API_URL, config_name: str = DEFAULT_CONFIG) -> None:
        self.api_url = api_url.rstrip("/")
        self.config_name = config_name
        self._cache: dict[str, Any] = {}
        self._repository = None
        self.mode = "api" if self._api_reachable() else "local"
        if self.mode == "local":
            self._repository = self._load_repository()

    # -- mode detection ------------------------------------------------------

    def _api_reachable(self) -> bool:
        try:
            response = requests.get(f"{self.api_url}/health", timeout=3)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _load_repository(self):
        from src.api.repository import HATFRepository
        from src.utils.config import load_config

        return HATFRepository(load_config(self.config_name))

    @property
    def mode_label(self) -> str:
        return (
            f"Live API ({self.api_url})"
            if self.mode == "api"
            else f"In-process model ({self.config_name})"
        )

    # -- plumbing ------------------------------------------------------------

    def _get(self, path: str, params: dict | None = None) -> Any:
        response = requests.get(f"{self.api_url}{path}", params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code >= 400:
            raise DataSourceError(response.json().get("detail", response.text))
        return response.json()

    def _memo(self, key: str, producer):
        if key not in self._cache:
            self._cache[key] = producer()
        return self._cache[key]

    # -- queries -------------------------------------------------------------

    def health(self) -> dict:
        return self._memo(
            "health",
            lambda: self._get("/health") if self.mode == "api" else {**self._repository.health(), "version": "0.1.0"},
        )

    def model_card(self) -> dict:
        return self._memo(
            "model_card",
            lambda: self._get("/model-card") if self.mode == "api" else self._repository.model_card(),
        )

    def metrics(self) -> dict:
        return self._memo(
            "metrics",
            lambda: self._get("/metrics") if self.mode == "api" else self._repository.metrics(),
        )

    def fairness(self) -> dict:
        return self._memo(
            "fairness",
            lambda: self._get("/fairness-report") if self.mode == "api" else self._repository.fairness(),
        )

    def cohort(self, week: int) -> pd.DataFrame:
        def produce() -> pd.DataFrame:
            if self.mode == "api":
                payload = self._get("/cohort", params={"week": week, "limit": 5000})
                return pd.DataFrame(payload["students"])
            return self._repository.cohort(week).reset_index(drop=True)

        return self._memo(f"cohort_{week}", produce)

    def cohort_summary(self, week: int) -> dict:
        def produce() -> dict:
            if self.mode == "api":
                payload = self._get("/cohort", params={"week": week, "limit": 1})
                return {k: v for k, v in payload.items() if k != "students"}
            return self._repository.cohort_summary(week)

        return self._memo(f"summary_{week}", produce)

    def student_ids(self) -> dict:
        def produce() -> dict:
            if self.mode == "api":
                return self._get("/students", params={"limit": 5000})
            return {
                "count": len(self._repository.student_ids),
                "student_ids": self._repository.student_ids,
                "demo_student_ids": self._repository.demo_student_ids,
            }

        return self._memo("students", produce)

    def trajectory(self, student_id: str) -> dict:
        def produce() -> dict:
            if self.mode == "api":
                return self._get(f"/students/{student_id}/risk")
            results = self._repository.trajectory(student_id)
            return {
                "student_id": student_id,
                "weeks": [r.week for r in results],
                "risk_probabilities": [r.risk_probability for r in results],
                "risk_levels": [r.risk_level for r in results],
                "confidence_scores": [r.confidence_score for r in results],
                "uncertainty_stds": [r.uncertainty_std for r in results],
                "requires_human_review": [r.requires_human_review for r in results],
                "student_context": self._repository.student_context(student_id),
            }

        return self._memo(f"trajectory_{student_id}", produce)

    def explanation(self, student_id: str, week: int) -> dict:
        def produce() -> dict:
            if self.mode == "api":
                return self._get(f"/students/{student_id}/explanation", params={"week": week})
            return self._repository.explanation(student_id, week)

        return self._memo(f"explanation_{student_id}_{week}", produce)

    # -- generator ground truth (synthetic data only) ------------------------

    def archetypes(self) -> dict[str, str]:
        """Simulated behaviour pattern per student, if the metadata file exists.

        This is generator ground truth for the synthetic cohort - it is not a
        model input and would not exist for real data. Shown in the UI purely so
        a reviewer can see what the model was looking at.
        """

        def produce() -> dict[str, str]:
            import json

            from src.utils.config import abs_path, load_config

            try:
                config = load_config(self.config_name)
                path = abs_path(config.data.raw_dir) / "generation_metadata.json"
                if path.exists():
                    return json.loads(path.read_text(encoding="utf-8")).get("student_archetypes", {})
            except Exception:  # noqa: BLE001 - purely decorative, never break the page
                return {}
            return {}

        return self._memo("archetypes", produce)
