"""Reproduce the paper's Table 2 comparison on this POC's data.

Trains every baseline plus HATF under **identical conditions** - same splits,
same seed, same class weighting, same validation-fitted calibration and operating
threshold - and writes the results to
``artifacts/metrics/baseline_comparison.json``.

Two ablations are included alongside the literature baselines, because they are
the two claims this project actually makes:

* **HATF (fixed windows)** - adaptive time windows switched off, isolating the
  paper's headline contribution.
* **HATF (no week embedding)** - isolating the addition that lifted early-week
  performance most.

Run from the project root::

    python -m scripts.run_baseline_comparison --config demo.yaml
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from src.features.build_features import load_processed
from src.features.sequence_utils import expand_student_weeks, truncate_sequences
from src.models.baselines import DEEP_BASELINES, build_classical_models, flatten_window
from src.models.calibration import PlattCalibrator
from src.models.hatf import build_model
from src.models.metrics import classification_metrics, tune_threshold, weekwise_metrics
from src.models.train import _sensitive_codes, evaluate_split, fit_sequence_model
from src.utils.config import AppConfig, abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger
from src.utils.seed import set_seed

LOGGER = get_logger(__name__)


def _score(labels: np.ndarray, probabilities: np.ndarray, weeks: np.ndarray, config: AppConfig,
           val: tuple[np.ndarray, np.ndarray]) -> dict[str, object]:
    """Calibrate on validation, tune the threshold there, then score the test split."""
    val_labels, val_probabilities = val

    calibrator = PlattCalibrator.fit(val_probabilities, val_labels)
    val_calibrated = calibrator(val_probabilities)
    probabilities = calibrator(probabilities)

    tuning = tune_threshold(
        val_labels, val_calibrated, max_flag_rate=config.inference.max_flag_rate
    )
    overall = classification_metrics(labels, probabilities, threshold=tuning["threshold"])
    per_week = weekwise_metrics(labels, probabilities, weeks, threshold=tuning["threshold"])

    first_week = min(int(m["week"]) for m in per_week.values())
    last_week = max(int(m["week"]) for m in per_week.values())
    return {
        "accuracy": overall["accuracy"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1_score": overall["f1_score"],
        "auc_roc": overall["auc_roc"],
        "decision_threshold": tuning["threshold"],
        "early_week_auc": per_week[f"week_{first_week}"]["auc_roc"],
        "early_week_f1": per_week[f"week_{first_week}"]["f1_score"],
        "final_week_auc": per_week[f"week_{last_week}"]["auc_roc"],
        "early_week": first_week,
    }


def _classical(config: AppConfig, dataset, train_rows, val_rows, test_rows) -> dict[str, dict]:
    """Logistic regression / random forest / SVM on hand-built aggregates."""
    results: dict[str, dict] = {}
    min_week, max_week = dataset.min_prediction_week, dataset.num_weeks

    def build(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx, weeks = expand_student_weeks(rows, min_week, max_week)
        features = flatten_window(dataset.x_scaled[idx], weeks)
        return features, dataset.y[idx].astype(int), weeks

    x_train, y_train, _ = build(train_rows)
    x_val, y_val, _ = build(val_rows)
    x_test, y_test, week_test = build(test_rows)

    for name, estimator in build_classical_models(config.seed).items():
        started = time.time()
        estimator.fit(x_train, y_train)
        val_probabilities = estimator.predict_proba(x_val)[:, 1]
        probabilities = estimator.predict_proba(x_test)[:, 1]

        results[name] = {
            **_score(y_test, probabilities, week_test, config, (y_val, val_probabilities)),
            "family": "classical",
            "parameters": None,
            "train_seconds": round(time.time() - started, 1),
        }
        LOGGER.info(
            "%-22s AUC %.4f | F1 %.4f | week-%d AUC %.4f",
            name,
            results[name]["auc_roc"],
            results[name]["f1_score"],
            results[name]["early_week"],
            results[name]["early_week_auc"],
        )
    return results


def _deep(config: AppConfig, dataset, train_rows, val_rows, test_rows, sensitive) -> dict[str, dict]:
    """Every deep baseline plus HATF and its two ablations."""
    results: dict[str, dict] = {}

    variants: list[tuple[str, str, dict]] = [
        *[(name, "deep", {}) for name in DEEP_BASELINES],
        ("HATF (fixed windows)", "ablation", {"adaptive_windows": False}),
        ("HATF (no week embedding)", "ablation", {"_disable_week_embedding": True}),
        ("HATF (proposed)", "proposed", {}),
    ]

    for name, family, overrides in variants:
        set_seed(config.seed)
        disable_week = overrides.pop("_disable_week_embedding", False)
        model_config = config.model.model_copy(update=overrides) if overrides else config.model

        if name in DEEP_BASELINES:
            model = DEEP_BASELINES[name](
                num_features=dataset.num_features,
                config=model_config,
                num_weeks=dataset.num_weeks,
            )
        else:
            model = build_model(
                num_features=dataset.num_features,
                config=model_config,
                num_weeks=dataset.num_weeks,
                static_cardinalities=list(dataset.metadata["static_cardinalities"]),
                static_columns=list(dataset.metadata["static_columns"]),
                sensitive_columns=list(config.fairness.sensitive_attributes),
            )
            if disable_week:
                # Freeze the embedding at zero so the model cannot tell which
                # horizon it is predicting for.
                model.week_embedding.weight.data.zero_()
                model.week_embedding.weight.requires_grad_(False)

        fit = fit_sequence_model(model, config, dataset, train_rows, val_rows, sensitive, label=name)

        val_out = evaluate_split(
            model, dataset, val_rows, mc_samples=config.inference.mc_samples, seed=config.seed
        )
        test_out = evaluate_split(
            model, dataset, test_rows, mc_samples=config.inference.mc_samples, seed=config.seed
        )

        results[name] = {
            **_score(
                test_out["labels"],
                test_out["probability"],
                test_out["weeks"],
                config,
                (val_out["labels"], val_out["probability"]),
            ),
            "family": family,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "train_seconds": round(float(fit["seconds"]), 1),
            "best_epoch": fit["best_epoch"],
            "best_val_auc": fit["best_val_auc"],
        }
        LOGGER.info(
            "%-22s AUC %.4f | F1 %.4f | week-%d AUC %.4f | %s params",
            name,
            results[name]["auc_roc"],
            results[name]["f1_score"],
            results[name]["early_week"],
            results[name]["early_week_auc"],
            f"{results[name]['parameters']:,}",
        )
    return results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Baseline comparison (paper Table 2).")
    parser.add_argument("--config", default="demo.yaml", help="Config name or path.")
    args = parser.parse_args()

    config = load_config(args.config)
    config.ensure_dirs()
    dataset = load_processed(config)

    train_rows = dataset.split_indices("train")
    val_rows = dataset.split_indices("val")
    test_rows = dataset.split_indices("test")
    sensitive = _sensitive_codes(dataset, list(config.fairness.sensitive_attributes))

    LOGGER.info("Comparing on %d test students, weeks %d-%d",
                len(test_rows), dataset.min_prediction_week, dataset.num_weeks)

    results = {
        **_classical(config, dataset, train_rows, val_rows, test_rows),
        **_deep(config, dataset, train_rows, val_rows, test_rows, sensitive),
    }

    ranked = sorted(results.items(), key=lambda kv: kv[1]["auc_roc"], reverse=True)
    proposed = results["HATF (proposed)"]
    best_other = max(
        (r for n, r in results.items() if r["family"] not in ("proposed", "ablation")),
        key=lambda r: r["auc_roc"],
    )
    best_other_name = next(
        n for n, r in results.items() if r is best_other
    )

    payload = {
        "profile": config.profile,
        "seed": config.seed,
        "note": (
            "Every model is trained on identical splits with the same seed, class "
            "weighting, input jitter, early-stopping rule, validation-fitted Platt "
            "calibration and validation-tuned operating threshold. Differences are "
            "attributable to the architecture. Deep baselines are ablations of HATF "
            "rather than reimplementations of their original papers."
        ),
        "test_students": int(len(test_rows)),
        "prediction_weeks": [dataset.min_prediction_week, dataset.num_weeks],
        "results": dict(ranked),
        "summary": {
            "ranking_by_auc": [name for name, _ in ranked],
            "best_non_hatf": best_other_name,
            "hatf_auc_gain_over_best_baseline": proposed["auc_roc"] - best_other["auc_roc"],
            "hatf_f1_gain_over_best_baseline": proposed["f1_score"] - best_other["f1_score"],
            "adaptive_window_auc_gain": proposed["auc_roc"] - results["HATF (fixed windows)"]["auc_roc"],
            "adaptive_window_early_week_auc_gain": (
                proposed["early_week_auc"] - results["HATF (fixed windows)"]["early_week_auc"]
            ),
            "week_embedding_early_week_auc_gain": (
                proposed["early_week_auc"] - results["HATF (no week embedding)"]["early_week_auc"]
            ),
        },
    }

    # Named per profile: the demo and full cohorts tell materially different
    # stories about capacity, and both are worth keeping.
    suffix = "" if config.profile == "demo" else f"_{config.profile}"
    output = abs_path(config.paths.metrics_dir) / f"baseline_comparison{suffix}.json"
    output.write_text(json_dumps(payload, indent=2), encoding="utf-8")

    LOGGER.info("Wrote %s", output)
    LOGGER.info("Ranking by AUC: %s", " > ".join(payload["summary"]["ranking_by_auc"]))
    LOGGER.info(
        "HATF vs best baseline (%s): AUC %+.4f | F1 %+.4f",
        best_other_name,
        payload["summary"]["hatf_auc_gain_over_best_baseline"],
        payload["summary"]["hatf_f1_gain_over_best_baseline"],
    )
    LOGGER.info(
        "Adaptive windows: AUC %+.4f overall, %+.4f at week %d",
        payload["summary"]["adaptive_window_auc_gain"],
        payload["summary"]["adaptive_window_early_week_auc_gain"],
        proposed["early_week"],
    )


if __name__ == "__main__":
    main()
