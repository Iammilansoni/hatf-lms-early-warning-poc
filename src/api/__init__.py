"""FastAPI service exposing HATF predictions, explanations and reports."""

from src.api.main import create_app

__all__ = ["create_app"]
