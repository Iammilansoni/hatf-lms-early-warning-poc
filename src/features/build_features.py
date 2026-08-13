"""Feature engineering pipeline.

Turns ``data/raw/*.csv`` into padded per-student sequences of shape
``(num_students, num_weeks, num_features)`` plus the metadata the rest of the
system needs (feature names, scaler statistics, splits, cohort baselines).

Leakage control is the central concern here, and it is enforced in four places:

1. **Split by student**, never by week - a student appears in exactly one split.
2. **Causal derived features only** - every engineered column at week ``t`` is a
   function of weeks ``<= t`` (differences against the previous week, cumulative
   sums, forward-fills, observation flags). :func:`build_causal_frame` is a pure
   function of the rows it is given, which is what ``tests/test_features.py``
   exploits to prove the property rather than assert it.
3. **Scaler fitted on training students only**, then applied everywhere.
4. **``final_dropout`` is never a feature** - it only ever leaves this module as
   the target array ``y``.

Run from the project root::

    python -m src.features.build_features --config demo.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.schemas import (
    NULLABLE_RAW_COLUMNS,
    SENSITIVE_ATTRIBUTES,
    FEATURE_SPECS,
    RAW_WEEKLY_FEATURES,
    validate_students_frame,
    validate_weekly_frame,
)
from src.utils.config import AppConfig, abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger
from src.utils.seed import new_rng

LOGGER = get_logger(__name__)

#: Order of the static categorical columns stored alongside each sequence.
STATIC_COLUMNS: tuple[str, ...] = ("course_id",) + SENSITIVE_ATTRIBUTES

SPLIT_CODES: dict[str, int] = {"train": 0, "val": 1, "test": 2}


@dataclass
class ProcessedDataset:
    """In-memory view of ``data/processed``.

    Attributes:
        x_scaled: ``(N, T, F)`` standardised features fed to the model.
        x_raw: ``(N, T, F)`` unscaled features, used to show educators real units.
        y: ``(N,)`` binary dropout labels.
        static: ``(N, len(STATIC_COLUMNS))`` integer category codes.
        split: ``(N,)`` split codes (see :data:`SPLIT_CODES`).
        student_ids: Row-aligned student identifiers.
        metadata: Everything persisted in ``metadata.json``.
    """

    x_scaled: np.ndarray
    x_raw: np.ndarray
    y: np.ndarray
    static: np.ndarray
    split: np.ndarray
    student_ids: list[str]
    metadata: dict

    @property
    def num_weeks(self) -> int:
        return int(self.x_scaled.shape[1])

    @property
    def num_features(self) -> int:
        return int(self.x_scaled.shape[2])

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata["feature_names"])

    @property
    def min_prediction_week(self) -> int:
        return int(self.metadata["min_prediction_week"])

    def index_of(self, student_id: str) -> int:
        """Row index for ``student_id``; raises ``KeyError`` if unknown."""
        try:
            return self._id_lookup[student_id]
        except KeyError as exc:  # pragma: no cover - message clarity only
            raise KeyError(f"Unknown student_id '{student_id}'") from exc

    def split_indices(self, name: str) -> np.ndarray:
        """Row indices belonging to ``train`` / ``val`` / ``test``."""
        return np.flatnonzero(self.split == SPLIT_CODES[name])

    def __post_init__(self) -> None:
        self._id_lookup = {sid: i for i, sid in enumerate(self.student_ids)}


# ---------------------------------------------------------------------------
# Causal feature construction
# ---------------------------------------------------------------------------


def build_causal_frame(
    weekly: pd.DataFrame, num_weeks: int, fill_values: dict[str, float]
) -> pd.DataFrame:
    """Add the derived features, using past weeks only.

    Args:
        weekly: Raw weekly rows for one or more students. May be truncated - the
            function never looks beyond the rows it is handed.
        num_weeks: Length of the full week grid to reindex onto. Weeks beyond the
            supplied rows are simply absent from the output.
        fill_values: Constants used for leading missing scores. These are derived
            from the *training* split only and are constant with respect to
            truncation, which is what keeps this function causal.

    Returns:
        A frame sorted by ``(student_id, week)`` containing the raw features plus
        every derived feature, with no missing values.
    """
    df = weekly.copy()
    df = df.sort_values(["student_id", "week"], kind="mergesort").reset_index(drop=True)

    # --- 1. Reindex onto a dense week grid ---------------------------------
    # A student with no LMS events in a week may simply be absent from the export.
    # That silence is signal, so materialise it as an explicit zero-activity week
    # rather than letting the sequence quietly shorten.
    present_weeks = int(df["week"].max()) if len(df) else 0
    target_weeks = min(num_weeks, present_weeks)
    if target_weeks > 0:
        grid = pd.MultiIndex.from_product(
            [sorted(df["student_id"].unique()), range(1, target_weeks + 1)],
            names=["student_id", "week"],
        )
        df = (
            df.set_index(["student_id", "week"])
            .reindex(grid)
            .reset_index()
        )

    counts = [spec.name for spec in RAW_WEEKLY_FEATURES if spec.name not in NULLABLE_RAW_COLUMNS]
    df[counts] = df[counts].fillna(0.0)

    grouped = df.groupby("student_id", sort=False)

    # --- 2. Observation flags, captured BEFORE any filling ------------------
    df["quiz_score_observed"] = df["quiz_avg_score"].notna().astype(float)
    df["assignment_score_observed"] = df["assignment_avg_score"].notna().astype(float)

    # --- 3. Forward-fill scores within a student (past-only) ----------------
    # A missing score means "nothing was graded this week", so the most recent
    # known performance is the best available estimate. Weeks before a student's
    # first graded item fall back to a training-set constant.
    for column in NULLABLE_RAW_COLUMNS:
        df[column] = grouped[column].ffill()
        df[column] = df[column].fillna(fill_values[column])

    grouped = df.groupby("student_id", sort=False)

    # --- 4. Week-over-week differences (week t vs week t-1) -----------------
    for source, target in (
        ("login_count", "login_count_delta"),
        ("session_minutes", "session_minutes_delta"),
        ("content_views", "content_views_delta"),
        ("quiz_avg_score", "quiz_avg_score_delta"),
        ("day_regularity", "day_regularity_delta"),
    ):
        df[target] = grouped[source].diff().fillna(0.0)

    # --- 5. Cumulative burden so far ----------------------------------------
    df["cum_missing_activities"] = grouped["missing_activities"].cumsum()
    df["cum_late_submissions"] = grouped["late_submissions"].cumsum()

    # --- 6. Simple flags -----------------------------------------------------
    df["inactive_week"] = (df["login_count"] <= 0).astype(float)

    ordered = ["student_id", "week"] + [spec.name for spec in FEATURE_SPECS]
    return df[ordered].astype({spec.name: "float32" for spec in FEATURE_SPECS})


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def split_students(
    students: pd.DataFrame, config: AppConfig, force_test_ids: set[str] | None = None
) -> pd.Series:
    """Assign each student to train / val / test, stratified by outcome.

    Splitting happens at the *student* level so that no student's weeks appear in
    two splits. The named demo students are forced into the test split, which
    means the walkthrough always shows genuinely held-out predictions.
    """
    rng = new_rng(config.seed)
    forced = force_test_ids or set()
    assignment = pd.Series(index=students["student_id"], dtype=object)

    for label, group in students.groupby("final_dropout"):
        ids = [sid for sid in group["student_id"].tolist() if sid not in forced]
        order = rng.permutation(len(ids))
        shuffled = [ids[i] for i in order]

        n = len(shuffled)
        n_train = int(round(config.features.train_ratio * n))
        n_val = int(round(config.features.val_ratio * n))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)

        assignment.loc[shuffled[:n_train]] = "train"
        assignment.loc[shuffled[n_train : n_train + n_val]] = "val"
        assignment.loc[shuffled[n_train + n_val :]] = "test"
        LOGGER.debug("label=%s train=%d val=%d test=%d", label, n_train, n_val, n - n_train - n_val)

    for sid in forced:
        if sid in assignment.index:
            assignment.loc[sid] = "test"

    return assignment


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_features(config: AppConfig) -> ProcessedDataset:
    """Run the whole pipeline and persist ``data/processed``."""
    config.ensure_dirs()
    raw_dir = abs_path(config.data.raw_dir)
    students = pd.read_csv(raw_dir / "students.csv")
    weekly = pd.read_csv(raw_dir / "weekly_engagement.csv")

    validate_students_frame(students)
    validate_weekly_frame(weekly, num_weeks=config.data.num_weeks)

    demo_ids: set[str] = set()
    meta_path = raw_dir / "generation_metadata.json"
    if meta_path.exists():
        demo_ids = set(json.loads(meta_path.read_text(encoding="utf-8")).get("demo_student_ids", []))

    # 1. Split first, so every statistic below can be fitted on training rows only.
    split_by_id = split_students(students, config, force_test_ids=demo_ids)
    students = students.assign(split=students["student_id"].map(split_by_id))
    train_ids = set(students.loc[students["split"] == "train", "student_id"])

    # 2. Fill constants for leading missing scores: training students only.
    train_rows = weekly[weekly["student_id"].isin(train_ids)]
    fill_values = {
        column: float(train_rows[column].dropna().mean()) for column in NULLABLE_RAW_COLUMNS
    }
    LOGGER.info("Score fill constants (train-only): %s", {k: round(v, 2) for k, v in fill_values.items()})

    # 3. Causal feature construction.
    features = build_causal_frame(weekly, config.data.num_weeks, fill_values)

    feature_names = [spec.name for spec in FEATURE_SPECS]
    num_weeks = config.data.num_weeks
    student_ids = students["student_id"].tolist()
    index_of = {sid: i for i, sid in enumerate(student_ids)}

    # 4. Dense (N, T, F) tensor. Rows are ordered exactly like `students`.
    x_raw = np.zeros((len(student_ids), num_weeks, len(feature_names)), dtype=np.float32)
    ordered = features.sort_values(["student_id", "week"], kind="mergesort")
    for sid, block in ordered.groupby("student_id", sort=False):
        row = index_of[sid]
        weeks = block["week"].to_numpy(dtype=int) - 1
        x_raw[row, weeks, :] = block[feature_names].to_numpy(dtype=np.float32)

    split_codes = students["split"].map(SPLIT_CODES).to_numpy(dtype=np.int64)
    train_mask = split_codes == SPLIT_CODES["train"]

    # 5. Standardise using training students' rows only.
    train_flat = x_raw[train_mask].reshape(-1, len(feature_names))
    mean = train_flat.mean(axis=0)
    std = train_flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)  # constant columns stay at zero
    x_scaled = ((x_raw - mean) / std).astype(np.float32)

    # 6. Static categorical context.
    static = np.zeros((len(student_ids), len(STATIC_COLUMNS)), dtype=np.int64)
    static_vocabs: dict[str, list[str]] = {}
    for col_idx, column in enumerate(STATIC_COLUMNS):
        categories = sorted(students[column].astype(str).unique())
        static_vocabs[column] = categories
        lookup = {value: code for code, value in enumerate(categories)}
        static[:, col_idx] = students[column].astype(str).map(lookup).to_numpy(dtype=np.int64)

    y = students["final_dropout"].to_numpy(dtype=np.int64)

    # 7. Cohort baselines (train-only) so explanations can say "vs cohort average".
    cohort_week_mean = x_raw[train_mask].mean(axis=0)
    cohort_week_std = x_raw[train_mask].std(axis=0)

    metadata = {
        "profile": config.profile,
        "seed": config.seed,
        "num_students": len(student_ids),
        "num_weeks": num_weeks,
        "num_features": len(feature_names),
        "min_prediction_week": config.features.min_prediction_week,
        "feature_names": feature_names,
        "feature_groups": {spec.name: spec.group for spec in FEATURE_SPECS},
        "derived_features": [spec.name for spec in FEATURE_SPECS if spec.derived],
        "student_ids": student_ids,
        "static_columns": list(STATIC_COLUMNS),
        "static_vocabs": static_vocabs,
        "static_cardinalities": [len(static_vocabs[c]) for c in STATIC_COLUMNS],
        "sensitive_attributes": list(config.fairness.sensitive_attributes),
        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
        "score_fill_values": fill_values,
        "demo_student_ids": sorted(demo_ids),
        "splits": {
            name: {
                "count": int((split_codes == code).sum()),
                "dropout_rate": float(y[split_codes == code].mean())
                if (split_codes == code).any()
                else 0.0,
            }
            for name, code in SPLIT_CODES.items()
        },
        "leakage_controls": [
            "split by student (never by week)",
            "derived features use week <= t only",
            "scaler and fill constants fitted on training students only",
            "final_dropout is never used as an input feature",
        ],
    }

    processed_dir = abs_path(config.data.processed_dir)
    np.savez_compressed(
        processed_dir / "sequences.npz",
        x_scaled=x_scaled,
        x_raw=x_raw,
        y=y,
        static=static,
        split=split_codes,
        cohort_week_mean=cohort_week_mean,
        cohort_week_std=cohort_week_std,
    )
    (processed_dir / "metadata.json").write_text(json_dumps(metadata, indent=2), encoding="utf-8")

    # A tidy long-format copy makes the engineered features easy to inspect in
    # pandas, the dashboard and a notebook without unpacking the tensor.
    features_with_context = features.merge(
        students[["student_id", "split", "final_dropout", *STATIC_COLUMNS]],
        on="student_id",
        how="left",
    )
    features_with_context.to_parquet(processed_dir / "features.parquet", index=False)

    LOGGER.info(
        "Processed %d students x %d weeks x %d features -> %s",
        len(student_ids),
        num_weeks,
        len(feature_names),
        processed_dir,
    )
    for name in SPLIT_CODES:
        info = metadata["splits"][name]
        LOGGER.info("  %-5s: %4d students, dropout rate %.1f%%", name, info["count"], 100 * info["dropout_rate"])

    return ProcessedDataset(
        x_scaled=x_scaled,
        x_raw=x_raw,
        y=y,
        static=static,
        split=split_codes,
        student_ids=student_ids,
        metadata=metadata,
    )


def load_processed(config: AppConfig) -> ProcessedDataset:
    """Load a previously built dataset from ``data/processed``."""
    processed_dir = abs_path(config.data.processed_dir)
    npz_path = processed_dir / "sequences.npz"
    meta_path = processed_dir / "metadata.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Processed data not found in {processed_dir}. "
            "Run `python -m src.features.build_features --config <profile>` first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as bundle:
        return ProcessedDataset(
            x_scaled=bundle["x_scaled"],
            x_raw=bundle["x_raw"],
            y=bundle["y"],
            static=bundle["static"],
            split=bundle["split"],
            student_ids=list(metadata["student_ids"]),
            metadata=metadata | {
                "cohort_week_mean": bundle["cohort_week_mean"].tolist(),
                "cohort_week_std": bundle["cohort_week_std"].tolist(),
            },
        )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build model-ready temporal features.")
    parser.add_argument("--config", default="base.yaml", help="Config name or path.")
    args = parser.parse_args()

    config = load_config(args.config)
    build_features(config)


if __name__ == "__main__":
    main()
