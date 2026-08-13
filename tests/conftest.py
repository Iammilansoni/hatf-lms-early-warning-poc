"""Shared pytest fixtures.

Tests run against the demo profile. Anything that needs the trained checkpoint
is skipped with an actionable message rather than failing, so a fresh clone can
run ``pytest`` before ``make pipeline`` and still get a useful signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.config import AppConfig, abs_path, load_config

DEMO_CONFIG = "demo.yaml"


@pytest.fixture(scope="session")
def config() -> AppConfig:
    """The demo configuration profile."""
    return load_config(DEMO_CONFIG)


@pytest.fixture(scope="session")
def tiny_config() -> AppConfig:
    """A deliberately tiny profile for tests that generate data from scratch."""
    cfg = load_config(DEMO_CONFIG)
    cfg.data.num_students = 60
    cfg.data.num_weeks = 6
    cfg.data.num_courses = 2
    cfg.data.demo_students_per_band = 1
    return cfg


def _require(path, what: str) -> None:
    if not abs_path(path).exists():
        pytest.skip(f"{what} not found. Run `make pipeline` (or `.\\make.ps1 pipeline`) first.")


@pytest.fixture(scope="session")
def processed(config: AppConfig):
    """The processed dataset, or skip if the pipeline has not been run."""
    from src.features.build_features import load_processed

    _require(config.data.processed_dir / "sequences.npz", "Processed data")
    return load_processed(config)


@pytest.fixture(scope="session")
def predictor(config: AppConfig, processed):
    """A loaded predictor, or skip if no checkpoint exists."""
    from src.models.predict import HATFPredictor

    _require(config.paths.model_dir / "model.pt", "Trained model")
    return HATFPredictor.load(config, dataset=processed)


@pytest.fixture(scope="session")
def api_client(config: AppConfig):
    """FastAPI test client with the real repository loaded."""
    from fastapi.testclient import TestClient

    from src.api.main import create_app

    _require(config.paths.model_dir / "model.pt", "Trained model")
    with TestClient(create_app(DEMO_CONFIG)) as client:
        yield client


@pytest.fixture(scope="session")
def demo_student(processed) -> str:
    """A stable student id that is guaranteed to exist."""
    ids = processed.metadata.get("demo_student_ids") or processed.student_ids
    return ids[0]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
