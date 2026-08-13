"""FastAPI application factory.

The model and processed dataset are loaded once during startup and held on
``app.state``, so a prediction request is a forward pass and nothing else.

Run from the project root::

    uvicorn src.api.main:app --reload --port 8000

The profile is selected with the ``HATF_CONFIG`` environment variable
(default ``demo.yaml``).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.repository import HATFRepository
from src.api.routes import API_VERSION, router
from src.utils.config import load_config
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)

DEFAULT_CONFIG = os.environ.get("HATF_CONFIG", "demo.yaml")

DESCRIPTION = """
Early-warning **decision support** for Learning Management Systems, implementing the
Hybrid Attention Temporal Framework (HATF) from the accepted research paper
*Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning
Management Systems*.

**Every prediction at week `t` uses weeks `1..t` only** - causal convolutions, a
unidirectional LSTM and a masked attention layer make future weeks unreachable.

Each response carries an uncertainty estimate from Monte Carlo Dropout and, on the
explanation endpoint, the weeks and behaviours the model actually relied on.

> This system is a decision-support tool. It does not replace human judgement. Risk
> flags indicate that a student may benefit from timely support and should be reviewed
> by an educator or advisor.

All data is **synthetic**. No real student records are used anywhere in this project.
"""

TAGS_METADATA = [
    {"name": "service", "description": "Health and model card."},
    {"name": "predictions", "description": "Single and batch risk assessment."},
    {"name": "students", "description": "Per-student trajectories and explanations."},
    {"name": "cohort", "description": "Cohort-level views for the educator dashboard."},
    {"name": "reports", "description": "Measured evaluation and fairness reports."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and dataset once, before the first request."""
    config_name = getattr(app.state, "config_name", DEFAULT_CONFIG)
    LOGGER.info("Starting HATF API with config '%s'", config_name)
    try:
        app.state.repository = HATFRepository(load_config(config_name))
    except FileNotFoundError as exc:
        # Fail loudly but stay up, so /health can explain what is missing rather
        # than the process dying with a stack trace.
        app.state.repository = None
        app.state.startup_error = str(exc)
        LOGGER.error("Startup failed: %s", exc)
    yield
    app.state.repository = None


def create_app(config_name: str | None = None) -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(
        title="HATF LMS Early Warning API",
        description=DESCRIPTION,
        version=API_VERSION,
        openapi_tags=TAGS_METADATA,
        lifespan=lifespan,
        contact={"name": "Milan Soni"},
        license_info={"name": "MIT"},
    )
    app.state.config_name = config_name or DEFAULT_CONFIG

    # The dashboard runs on a different port; in a local POC any origin is fine.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/", tags=["service"], include_in_schema=False)
    def root() -> JSONResponse:
        """Point a browser at something useful instead of a 404."""
        return JSONResponse(
            {
                "name": "HATF LMS Early Warning API",
                "version": API_VERSION,
                "docs": "/docs",
                "health": "/health",
                "model_card": "/model-card",
                "note": "Synthetic data only. Decision support, not automated decision making.",
            }
        )

    return app


app = create_app()
