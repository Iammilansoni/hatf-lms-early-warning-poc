"""Typed configuration objects loaded from YAML.

Every runnable entry point in this project takes a ``--config`` path so that the
demo profile and the full profile differ only by data, never by code.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class DataConfig(BaseModel):
    """Synthetic data generation settings."""

    num_students: int = Field(gt=0)
    num_weeks: int = Field(gt=2)
    num_courses: int = Field(gt=0)
    dropout_target_rate: float = Field(gt=0.0, lt=1.0)
    label_noise_rate: float = Field(ge=0.0, lt=0.5)
    propensity_noise: float = Field(ge=0.0)
    demo_students_per_band: int = Field(ge=0)
    raw_dir: Path
    processed_dir: Path


class FeatureConfig(BaseModel):
    """Feature engineering and split settings."""

    min_prediction_week: int = Field(ge=2)
    include_derived: bool = True
    train_ratio: float = Field(gt=0.0, lt=1.0)
    val_ratio: float = Field(gt=0.0, lt=1.0)
    test_ratio: float = Field(gt=0.0, lt=1.0)

    @field_validator("test_ratio")
    @classmethod
    def _ratios_sum_to_one(cls, v: float, info: Any) -> float:
        train = info.data.get("train_ratio", 0.0)
        val = info.data.get("val_ratio", 0.0)
        if abs(train + val + v - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        return v


class ModelConfig(BaseModel):
    """HATF architecture hyper-parameters."""

    hidden_size: int = Field(gt=0)
    kernel_sizes: list[int]
    conv_channels_per_scale: int = Field(gt=0)
    adaptive_windows: bool = True
    lstm_layers: int = Field(gt=0)
    num_heads: int = Field(gt=0)
    dropout_rate: float = Field(ge=0.0, lt=1.0)
    static_embed_dim: int = Field(gt=0)
    use_static_features: bool = True
    include_sensitive_in_model: bool = False

    @field_validator("kernel_sizes")
    @classmethod
    def _kernels_positive(cls, v: list[int]) -> list[int]:
        if not v or any(k <= 0 for k in v):
            raise ValueError("kernel_sizes must be a non-empty list of positive integers")
        return v


class TrainingConfig(BaseModel):
    """Optimisation settings."""

    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    lr_scheduler_patience: int = Field(default=4, gt=0)
    input_noise_std: float = Field(default=0.0, ge=0.0)
    patience: int = Field(gt=0)
    class_weighting: bool = True
    grad_clip: float = Field(ge=0.0)
    fairness_lambda: float = Field(ge=0.0)
    num_workers: int = Field(ge=0)


class InferenceConfig(BaseModel):
    """Prediction-time settings (MC dropout, thresholds, explanation size)."""

    mc_samples: int = Field(gt=0)
    risk_threshold: float = Field(gt=0.0, lt=1.0)
    use_tuned_threshold: bool = True
    max_flag_rate: float = Field(default=0.40, gt=0.0, le=1.0)
    high_band_margin: float = Field(default=0.45, gt=0.0, lt=1.0)
    uncertainty_review_threshold: float = Field(ge=0.0)
    borderline_review_band: float = Field(ge=0.0)
    top_k_attention_weeks: int = Field(gt=0)
    top_k_indicators: int = Field(gt=0)


class FairnessConfig(BaseModel):
    """Which attributes fairness is measured across."""

    sensitive_attributes: list[str]
    min_group_size: int = Field(ge=1)


class PathsConfig(BaseModel):
    """Artifact output locations."""

    artifacts_dir: Path
    model_dir: Path
    metrics_dir: Path
    fairness_dir: Path
    explanations_dir: Path
    plots_dir: Path
    predictions_dir: Path


class AppConfig(BaseModel):
    """Root configuration object."""

    seed: int
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    training: TrainingConfig
    inference: InferenceConfig
    fairness: FairnessConfig
    paths: PathsConfig

    # Populated by ``load_config`` so artifacts can record their provenance.
    profile: str = "base"

    def ensure_dirs(self) -> None:
        """Create every configured output directory (idempotent)."""
        for path in (
            self.data.raw_dir,
            self.data.processed_dir,
            self.paths.model_dir,
            self.paths.metrics_dir,
            self.paths.fairness_dir,
            self.paths.explanations_dir,
            self.paths.plots_dir,
            self.paths.predictions_dir,
        ):
            abs_path(path).mkdir(parents=True, exist_ok=True)


def abs_path(path: str | Path) -> Path:
    """Resolve ``path`` relative to the project root unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_config_path(name_or_path: str | Path) -> Path:
    """Accept ``demo``, ``demo.yaml`` or a full path and return an existing file."""
    candidate = Path(name_or_path)
    options = [candidate, CONFIG_DIR / candidate.name]
    if candidate.suffix != ".yaml":
        options.extend([CONFIG_DIR / f"{candidate.name}.yaml", Path(f"{candidate}.yaml")])
    for option in options:
        resolved = abs_path(option)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Could not resolve config '{name_or_path}' (looked in {CONFIG_DIR})")


def _load_raw(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load a YAML file, resolving a single-level or chained ``extends`` key."""
    seen = _seen or set()
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular 'extends' chain detected at {path}")
    seen.add(path)

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    parent_name = raw.pop("extends", None)
    if parent_name is None:
        return raw

    parent_path = (path.parent / parent_name).resolve()
    if not parent_path.is_file():
        parent_path = resolve_config_path(parent_name)
    return _deep_merge(_load_raw(parent_path, seen), raw)


def load_config(name_or_path: str | Path = "base.yaml") -> AppConfig:
    """Load and validate a configuration profile.

    Args:
        name_or_path: ``"demo"``, ``"demo.yaml"`` or an explicit path.

    Returns:
        A validated :class:`AppConfig`.
    """
    path = resolve_config_path(name_or_path)
    raw = _load_raw(path)
    config = AppConfig(**raw, profile=path.stem)
    return config
