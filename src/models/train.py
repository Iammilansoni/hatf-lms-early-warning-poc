"""Training and evaluation pipeline.

One model serves every prediction week. Instead of fitting a separate classifier
per week, each student contributes one training example per week from
``features.min_prediction_week`` onwards, each truncated to the weeks available
at that point. The model therefore learns to answer "what does this student's
history *so far* imply?" - which is exactly the early-warning question - and the
week-wise metrics fall out of the same checkpoint.

The script writes every artifact the API and dashboard read:

    artifacts/model/model.pt
    artifacts/model/model_card.json
    artifacts/metrics/overall_metrics.json
    artifacts/metrics/weekwise_metrics.json
    artifacts/metrics/uncertainty_metrics.json
    artifacts/metrics/training_metadata.json
    artifacts/fairness/fairness_report.json

Run from the project root::

    python -m src.models.train --config demo.yaml
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.features.build_features import ProcessedDataset, load_processed
from src.features.sequence_utils import SequenceDataset, make_dataloader
from src.models.fairness import (
    batch_demographic_parity_penalty,
    counterfactual_invariance,
    fairness_report,
    individual_fairness_consistency,
)
from src.models.hatf import HATFModel, build_model
from src.models.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    earliest_reliable_week,
    tune_threshold,
    weekwise_metrics,
)
from src.models.calibration import PlattCalibrator
from src.models.predict import CHECKPOINT_NAME, run_inference
from src.models.uncertainty import expected_calibration_error, uncertainty_report
from src.utils.config import AppConfig, abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger
from src.utils.seed import set_seed

LOGGER = get_logger(__name__)

#: F1 a week must reach before we describe predictions from it as usable.
EARLY_WARNING_F1_TARGET = 0.60


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sensitive_codes(dataset: ProcessedDataset, attributes: list[str]) -> np.ndarray:
    """``(N, K)`` integer codes for the configured sensitive attributes."""
    columns = dataset.metadata["static_columns"]
    indices = [columns.index(name) for name in attributes if name in columns]
    if not indices:
        return np.zeros((len(dataset.student_ids), 0), dtype=np.int64)
    return dataset.static[:, indices]


def _sensitive_labels(dataset: ProcessedDataset, attributes: list[str], rows: np.ndarray) -> dict[str, np.ndarray]:
    """Human-readable group labels for the given rows, per sensitive attribute."""
    columns = dataset.metadata["static_columns"]
    vocabs = dataset.metadata["static_vocabs"]
    out: dict[str, np.ndarray] = {}
    for name in attributes:
        if name not in columns:
            continue
        column_idx = columns.index(name)
        vocab = vocabs[name]
        out[name] = np.array([vocab[int(code)] for code in dataset.static[rows, column_idx]])
    return out


def evaluate_split(
    model: HATFModel,
    dataset: ProcessedDataset,
    student_rows: np.ndarray,
    mc_samples: int,
    seed: int,
    calibrator: PlattCalibrator | None = None,
) -> dict[str, np.ndarray]:
    """Run inference over every ``(student, week)`` pair in a split."""
    weeks = np.arange(dataset.min_prediction_week, dataset.num_weeks + 1, dtype=np.int64)
    rows = np.repeat(student_rows, len(weeks))
    week_column = np.tile(weeks, len(student_rows))

    outputs = run_inference(
        model,
        dataset.x_scaled,
        dataset.static,
        rows,
        week_column,
        mc_samples=mc_samples,
        batch_size=512,
        seed=seed,
        calibrator=calibrator,
    )
    outputs["labels"] = dataset.y[rows].astype(int)
    return outputs


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def fit_sequence_model(
    model: nn.Module,
    config: AppConfig,
    dataset: ProcessedDataset,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    sensitive_codes: np.ndarray,
    label: str = "model",
) -> dict[str, object]:
    """Train any sequence model under this project's fixed protocol.

    Shared by HATF and every baseline so the comparison in
    ``artifacts/metrics/baseline_comparison.json`` differs by architecture and
    nothing else: same batches, same seed, same class weighting, same input
    jitter, same fairness penalty, same early-stopping rule.

    Returns:
        ``{"state_dict", "history", "best_val_auc", "best_epoch", "epochs_run", "seconds"}``.
        The model is left holding the best checkpoint, not the last one.
    """
    started = time.time()
    min_week = dataset.min_prediction_week
    max_week = dataset.num_weeks

    train_dataset = SequenceDataset(
        dataset.x_scaled, dataset.y, dataset.static, train_rows, min_week, max_week, sensitive_codes
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = make_dataloader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        generator=generator,
    )

    train_labels = dataset.y[train_rows]
    positives = max(int(train_labels.sum()), 1)
    negatives = max(len(train_labels) - positives, 1)
    pos_weight = torch.tensor(
        negatives / positives if config.training.class_weighting else 1.0, dtype=torch.float32
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=config.training.lr_scheduler_patience
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_val_auc = -np.inf
    best_epoch = -1
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.training.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "bce": 0.0, "fairness": 0.0}
        batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            features = batch["x"]
            if config.training.input_noise_std > 0:
                noise = torch.randn_like(features) * config.training.input_noise_std
                features = features + noise * batch["mask"].unsqueeze(-1).to(features.dtype)

            output = model(features, batch["mask"], batch["static"])
            bce = criterion(output.logit, batch["y"])

            loss = bce
            fairness_term = torch.tensor(0.0)
            if config.training.fairness_lambda > 0 and sensitive_codes.shape[1] > 0:
                fairness_term = batch_demographic_parity_penalty(
                    torch.sigmoid(output.logit), batch["sensitive"]
                )
                loss = loss + config.training.fairness_lambda * fairness_term

            loss.backward()
            if config.training.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
            optimizer.step()

            totals["loss"] += float(loss.detach())
            totals["bce"] += float(bce.detach())
            totals["fairness"] += float(fairness_term.detach())
            batches += 1

        model.eval()
        val_outputs = evaluate_split(model, dataset, val_rows, mc_samples=1, seed=config.seed)
        val_metrics = classification_metrics(
            val_outputs["labels"], val_outputs["deterministic"], threshold=0.5
        )
        val_auc = float(val_metrics["auc_roc"])
        scheduler.step(val_auc)

        history.append(
            {
                "epoch": epoch,
                "train_loss": totals["loss"] / max(batches, 1),
                "train_bce": totals["bce"] / max(batches, 1),
                "train_fairness_penalty": totals["fairness"] / max(batches, 1),
                "val_auc_roc": val_auc,
                "val_f1_at_0.5": float(val_metrics["f1_score"]),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        LOGGER.info(
            "[%s] epoch %2d/%d | loss %.4f (bce %.4f, fair %.4f) | val AUC %.4f | val F1@0.5 %.4f",
            label,
            epoch,
            config.training.epochs,
            history[-1]["train_loss"],
            history[-1]["train_bce"],
            history[-1]["train_fairness_penalty"],
            val_auc,
            val_metrics["f1_score"],
        )

        if val_auc > best_val_auc + 1e-5:
            best_val_auc, best_epoch, stale = val_auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.training.patience:
                LOGGER.info("[%s] early stopping at epoch %d (best epoch %d)", label, epoch, best_epoch)
                break

    if best_state is None:  # pragma: no cover - only if epochs == 0
        raise RuntimeError(f"training produced no checkpoint for {label}")
    model.load_state_dict(best_state)

    return {
        "state_dict": best_state,
        "history": history,
        "best_val_auc": best_val_auc,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seconds": time.time() - started,
        "positive_class_weight": float(pos_weight),
    }


def train_model(config: AppConfig, dataset: ProcessedDataset | None = None) -> dict[str, object]:
    """Train HATF, evaluate it and write every artifact. Returns the run summary."""
    started = time.time()
    set_seed(config.seed)
    config.ensure_dirs()

    dataset = dataset or load_processed(config)
    attributes = list(config.fairness.sensitive_attributes)
    sensitive_codes = _sensitive_codes(dataset, attributes)

    train_rows = dataset.split_indices("train")
    val_rows = dataset.split_indices("val")
    test_rows = dataset.split_indices("test")
    LOGGER.info(
        "Split sizes - train=%d val=%d test=%d students", len(train_rows), len(val_rows), len(test_rows)
    )

    min_week = dataset.min_prediction_week
    max_week = dataset.num_weeks

    model = build_model(
        num_features=dataset.num_features,
        config=config.model,
        num_weeks=dataset.num_weeks,
        static_cardinalities=list(dataset.metadata["static_cardinalities"]),
        static_columns=list(dataset.metadata["static_columns"]),
        sensitive_columns=attributes,
    )
    LOGGER.info("HATF model: %s trainable parameters", f"{model.num_parameters:,}")
    LOGGER.info("Static features fed to the model: %s", model.architecture_summary()["static_features_used"])
    LOGGER.info("Adaptive time windows: %s", config.model.adaptive_windows)

    fit = fit_sequence_model(
        model, config, dataset, train_rows, val_rows, sensitive_codes, label="HATF"
    )
    history = fit["history"]
    best_epoch = fit["best_epoch"]
    best_val_auc = fit["best_val_auc"]
    pos_weight = torch.tensor(fit["positive_class_weight"])
    train_seconds = time.time() - started


    # --- Calibration: validation only --------------------------------------
    # Class weighting inflates the raw sigmoid outputs, so they rank well but do
    # not read as probabilities. Platt scaling puts them back on an honest scale
    # without touching the ranking (and therefore without touching ROC-AUC).
    val_outputs = evaluate_split(
        model, dataset, val_rows, mc_samples=config.inference.mc_samples, seed=config.seed
    )
    ece_before = expected_calibration_error(val_outputs["probability"], val_outputs["labels"])
    calibrator = PlattCalibrator.fit(val_outputs["probability"], val_outputs["labels"])

    val_outputs = evaluate_split(
        model,
        dataset,
        val_rows,
        mc_samples=config.inference.mc_samples,
        seed=config.seed,
        calibrator=calibrator,
    )
    ece_after = expected_calibration_error(val_outputs["probability"], val_outputs["labels"])
    LOGGER.info(
        "Platt calibration: slope %.3f, intercept %.3f | validation ECE %.4f -> %.4f",
        calibrator.slope,
        calibrator.intercept,
        ece_before,
        ece_after,
    )

    # --- Threshold tuning: validation only ---------------------------------
    tuning = tune_threshold(
        val_outputs["labels"],
        val_outputs["probability"],
        max_flag_rate=config.inference.max_flag_rate,
    )
    decision_threshold = tuning["threshold"]
    LOGGER.info(
        "Operating threshold from validation: %.3f (F%.0f %.4f | F1 %.4f | P %.4f | R %.4f | flags %.1f%% of cohort)",
        decision_threshold,
        tuning["beta"],
        tuning["fbeta"],
        tuning["f1"],
        tuning["precision"],
        tuning["recall"],
        100 * tuning["flag_rate"],
    )

    # --- Test evaluation ----------------------------------------------------
    test_outputs = evaluate_split(
        model,
        dataset,
        test_rows,
        mc_samples=config.inference.mc_samples,
        seed=config.seed,
        calibrator=calibrator,
    )
    labels = test_outputs["labels"]
    probabilities = test_outputs["probability"]
    weeks = test_outputs["weeks"]

    overall_tuned = classification_metrics(labels, probabilities, threshold=decision_threshold)
    overall_default = classification_metrics(labels, probabilities, threshold=0.5)
    per_week = weekwise_metrics(labels, probabilities, weeks, threshold=decision_threshold)
    final_week_metrics = classification_metrics(
        labels[weeks == max_week], probabilities[weeks == max_week], threshold=decision_threshold
    )

    uncertainty = uncertainty_report(
        test_outputs["samples"],
        labels,
        decision_threshold=decision_threshold,
        uncertainty_review_threshold=config.inference.uncertainty_review_threshold,
        borderline_review_band=config.inference.borderline_review_band,
    )

    # Fairness is measured on one prediction per student (the final week) so each
    # student counts once - repeating students across weeks would distort the rates.
    final_selector = weeks == max_week
    final_rows = test_outputs["rows"][final_selector]

    # Individual fairness: the paper's third criterion. Neighbours are found in
    # behaviour space (the flattened observed sequence), never using demographics.
    individual = individual_fairness_consistency(
        dataset.x_scaled[final_rows].reshape(len(final_rows), -1),
        probabilities[final_selector],
    )
    static_columns = list(dataset.metadata["static_columns"])
    individual["counterfactual"] = counterfactual_invariance(
        predict_fn=lambda static: run_inference(
            model,
            dataset.x_scaled,
            static,
            final_rows,
            np.full(len(final_rows), max_week, dtype=np.int64),
            mc_samples=1,
            seed=config.seed,
            calibrator=calibrator,
        )["deterministic"],
        static=dataset.static,
        sensitive_columns=[static_columns.index(a) for a in attributes if a in static_columns],
        vocab_sizes=list(dataset.metadata["static_cardinalities"]),
    )
    LOGGER.info(
        "Individual fairness: consistency %.4f | counterfactual max change %.2e (%s)",
        individual["consistency"],
        individual["counterfactual"]["max_prediction_change"],
        "satisfied" if individual["counterfactual"]["satisfied"] else "NOT satisfied",
    )

    fairness = fairness_report(
        labels[final_selector],
        probabilities[final_selector],
        sensitive=_sensitive_labels(dataset, attributes, final_rows),
        decision_threshold=decision_threshold,
        min_group_size=config.fairness.min_group_size,
        individual=individual,
        context={
            "split": "test",
            "evaluated_at_week": int(max_week),
            "one_row_per_student": True,
            "fairness_lambda": config.training.fairness_lambda,
            "sensitive_attributes_in_model": config.model.include_sensitive_in_model,
        },
    )

    # --- Persist ------------------------------------------------------------
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_dir = abs_path(config.paths.model_dir)
    metrics_dir = abs_path(config.paths.metrics_dir)
    fairness_dir = abs_path(config.paths.fairness_dir)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": config.model.model_dump(),
            "static_columns": list(dataset.metadata["static_columns"]),
            "static_cardinalities": list(dataset.metadata["static_cardinalities"]),
            "sensitive_columns": attributes,
            "feature_names": dataset.feature_names,
            "num_features": dataset.num_features,
            "num_weeks": dataset.num_weeks,
            "min_prediction_week": min_week,
            "decision_threshold": decision_threshold,
            "calibration": calibrator.to_dict(),
            "profile": config.profile,
            "seed": config.seed,
            "trained_at": trained_at,
        },
        model_dir / CHECKPOINT_NAME,
    )

    training_metadata = {
        "profile": config.profile,
        "seed": config.seed,
        "trained_at": trained_at,
        "training_seconds": round(train_seconds, 1),
        "device": "cpu",
        "epochs_run": len(history),
        "epochs_configured": config.training.epochs,
        "best_epoch": best_epoch,
        "best_val_auc_roc": best_val_auc,
        "early_stopping_metric": "validation ROC-AUC",
        "decision_threshold": decision_threshold,
        "decision_threshold_source": (
            f"Smoothed F{tuning['beta']:.0f}-optimal on the validation split, subject to flagging "
            f"at most {100 * tuning['max_flag_rate']:.0f}% of the cohort. F2 weights recall twice "
            "as heavily as precision because missing a student who needed support is a worse error "
            "than an unnecessary check-in; the flag-rate cap keeps the result actionable."
        ),
        "input_noise_std": config.training.input_noise_std,
        "calibration": {
            "method": "Platt scaling fitted on the validation split",
            **calibrator.to_dict(),
            "validation_ece_before": ece_before,
            "validation_ece_after": ece_after,
            "note": (
                "Monotonic, so ROC-AUC and all ranking metrics are unchanged. It only "
                "puts the probabilities on a scale where 0.30 means roughly a 30% chance."
            ),
        },
        "validation_at_tuned_threshold": tuning,
        "positive_class_weight": float(pos_weight),
        "fairness_lambda": config.training.fairness_lambda,
        "mc_samples": config.inference.mc_samples,
        "num_parameters": model.num_parameters,
        "architecture": model.architecture_summary(),
        "dataset": {
            "num_students": len(dataset.student_ids),
            "num_weeks": dataset.num_weeks,
            "num_features": dataset.num_features,
            "feature_names": dataset.feature_names,
            "splits": dataset.metadata["splits"],
            "min_prediction_week": min_week,
        },
        "history": history,
    }

    overall_metrics = {
        "profile": config.profile,
        "split": "test",
        "note": (
            "Computed from held-out test students, pooled over every prediction week "
            f"from week {min_week} to week {max_week}. Probabilities are MC-dropout means "
            f"over {config.inference.mc_samples} stochastic passes."
        ),
        "decision_threshold": decision_threshold,
        "pooled_all_weeks": overall_tuned,
        "pooled_all_weeks_at_0.5": overall_default,
        "confidence_intervals_95": bootstrap_confidence_intervals(
            labels,
            probabilities,
            groups=test_outputs["rows"],
            threshold=decision_threshold,
            seed=config.seed,
        ),
        "confidence_interval_note": (
            f"Percentile bootstrap over {len(test_rows)} held-out students (resampled at the "
            "student level, not the row level). The intervals are wide because the test split "
            "is small - that is a property of this POC, not something to round away."
        ),
        "final_week": final_week_metrics,
        "earliest_week_reaching_f1_target": earliest_reliable_week(per_week, EARLY_WARNING_F1_TARGET),
        "f1_target_used": EARLY_WARNING_F1_TARGET,
    }

    weekwise_payload = {
        "profile": config.profile,
        "split": "test",
        "decision_threshold": decision_threshold,
        "min_prediction_week": min_week,
        "note": (
            "Each week uses only weeks 1..t of every student's history. The trend across "
            "weeks is the honest picture of how early this system becomes useful."
        ),
        "weeks": per_week,
    }

    (metrics_dir / "training_metadata.json").write_text(json_dumps(training_metadata, indent=2), encoding="utf-8")
    (metrics_dir / "overall_metrics.json").write_text(json_dumps(overall_metrics, indent=2), encoding="utf-8")
    (metrics_dir / "weekwise_metrics.json").write_text(json_dumps(weekwise_payload, indent=2), encoding="utf-8")
    (metrics_dir / "uncertainty_metrics.json").write_text(json_dumps(uncertainty, indent=2), encoding="utf-8")
    (fairness_dir / "fairness_report.json").write_text(json_dumps(fairness, indent=2), encoding="utf-8")

    _write_model_card(config, model, training_metadata, overall_metrics, fairness, uncertainty, model_dir)

    LOGGER.info(
        "TEST | AUC %.4f | F1 %.4f | F2 %.4f | precision %.4f | recall %.4f (threshold %.2f)",
        overall_tuned["auc_roc"],
        overall_tuned["f1_score"],
        overall_tuned["f2_score"],
        overall_tuned["precision"],
        overall_tuned["recall"],
        decision_threshold,
    )
    LOGGER.info(
        "Week %d F1 %.4f -> week %d F1 %.4f",
        min_week,
        per_week[f"week_{min_week}"]["f1_score"],
        max_week,
        per_week[f"week_{max_week}"]["f1_score"],
    )
    LOGGER.info("Artifacts written to %s", abs_path(config.paths.artifacts_dir))

    return {
        "training_metadata": training_metadata,
        "overall_metrics": overall_metrics,
        "weekwise_metrics": weekwise_payload,
        "uncertainty_metrics": uncertainty,
        "fairness_report": fairness,
    }


# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------


def _write_model_card(
    config: AppConfig,
    model: HATFModel,
    training_metadata: dict,
    overall_metrics: dict,
    fairness: dict,
    uncertainty: dict,
    model_dir: Path,
) -> None:
    """Write the machine-readable model card served by ``GET /model-card``."""
    pooled = overall_metrics["pooled_all_weeks"]
    card = {
        "model_name": "HATF - Hybrid Attention Temporal Framework",
        "version": training_metadata["trained_at"],
        "profile": config.profile,
        "task": "Early prediction of student dropout risk from weekly LMS engagement",
        "research_connection": {
            "paper_title": (
                "Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction "
                "in Learning Management Systems"
            ),
            "authors": [
                "Pradeep Jha",
                "Manju Mathur",
                "Abhay Purohit",
                "Milan Soni",
                "Avadhi Singhal",
                "Abhilash Joshi",
            ],
            "affiliation": (
                "Department of Computer Science & Engineering, Global Institute of Technology, "
                "Jaipur, Rajasthan, India"
            ),
            "venue": (
                "8th Parul University International Conference on Engineering & Technology "
                "(PiCET-2026), 1-2 May 2026"
            ),
            "proceedings": "IET Conference Proceedings (Scopus indexed)",
            "paper_id": "PU/PiCET26/COP/327",
            "status": "Presented at PiCET-2026; in press with IET Conference Proceedings",
            "author_note": "Milan Soni is the fourth of six authors.",
            "paper_reported_results": {
                "note": (
                    "The paper's own results on THREE REAL LMS datasets (7,935 students across "
                    "45 courses). Reproduced here for context only - they are not this POC's "
                    "numbers and the two are not comparable."
                ),
                "datasets": "Computer science (2,847), business (1,932), engineering (3,156)",
                "f1_score": 94.2,
                "auc_roc": 96.1,
                "accuracy": 92.4,
                "precision": 91.2,
                "week_2_f1": 78.9,
                "week_2_auc": 83.2,
                "calibration_error": 0.034,
            },
            "poc_relationship": (
                "This proof of concept re-implements the HATF architecture and evaluation "
                "protocol on SYNTHETIC data. The metrics below are the POC's own measured "
                "results and are not the paper's reported results on real LMS datasets. It also "
                "delivers one of the paper's stated future-work items: 'Implementation as an "
                "actual LMS platform or dashboard, which provides educators with instant "
                "notifications to support students on time.'"
            ),
        },
        "intended_use": {
            "primary": (
                "Decision support for educators and academic advisors: surface students who "
                "may benefit from timely, proactive outreach."
            ),
            "users": ["Course instructors", "Academic advisors", "Student success teams"],
            "human_in_the_loop": True,
        },
        "out_of_scope_use": [
            "Automated academic penalties, deregistration or funding decisions",
            "Any decision made without a human reviewing the student's context",
            "Deployment on real student data without local validation and governance review",
            "Ranking or comparing individual educators or cohorts",
        ],
        "training_data": {
            "source": "Synthetic (see src/data/generate_synthetic.py)",
            "students": training_metadata["dataset"]["num_students"],
            "weeks": training_metadata["dataset"]["num_weeks"],
            "features": training_metadata["dataset"]["num_features"],
            "splits": training_metadata["dataset"]["splits"],
            "contains_personal_data": False,
        },
        "architecture": model.architecture_summary(),
        "performance_summary": {
            "split": "held-out test students",
            "decision_threshold": overall_metrics["decision_threshold"],
            "auc_roc": pooled["auc_roc"],
            "f1_score": pooled["f1_score"],
            "precision": pooled["precision"],
            "recall": pooled["recall"],
            "accuracy": pooled["accuracy"],
            "final_week_f1": overall_metrics["final_week"]["f1_score"],
            "earliest_week_reaching_f1_target": overall_metrics["earliest_week_reaching_f1_target"],
            "auc_roc_95ci": [
                overall_metrics["confidence_intervals_95"]["auc_roc"]["lower"],
                overall_metrics["confidence_intervals_95"]["auc_roc"]["upper"],
            ],
            "f1_score_95ci": [
                overall_metrics["confidence_intervals_95"]["f1_score"]["lower"],
                overall_metrics["confidence_intervals_95"]["f1_score"]["upper"],
            ],
        },
        "uncertainty_summary": {
            "method": "Monte Carlo Dropout",
            "mc_samples": uncertainty["mc_samples"],
            "mean_confidence": uncertainty["mean_confidence"],
            "mean_uncertainty_std": uncertainty["mean_uncertainty_std"],
            "expected_calibration_error": uncertainty["expected_calibration_error"],
            "share_flagged_for_review": uncertainty["share_flagged_for_review"],
        },
        "fairness_summary": {
            "sensitive_attributes": list(config.fairness.sensitive_attributes),
            "sensitive_attributes_used_as_model_inputs": config.model.include_sensitive_in_model,
            "fairness_lambda": config.training.fairness_lambda,
            "worst_demographic_parity_difference": fairness["summary"][
                "worst_demographic_parity_difference"
            ],
            "worst_equalized_odds_difference": fairness["summary"]["worst_equalized_odds_difference"],
            "worst_equalized_odds_ratio": fairness["summary"]["worst_equalized_odds_ratio"],
            "individual_fairness_consistency": fairness["individual_fairness"].get("consistency"),
            "counterfactually_invariant": fairness["individual_fairness"]
            .get("counterfactual", {})
            .get("satisfied"),
            "attribute_with_largest_parity_gap": fairness["summary"]["attribute_with_largest_parity_gap"],
        },
        "limitations": [
            "Trained and evaluated entirely on synthetic data; real student behaviour differs.",
            "Not validated for production use; no external or longitudinal validation exists.",
            "Predictions are probabilistic, not deterministic statements about a person.",
            "Fairness is measured, but measurement cannot eliminate bias.",
            "Sparse engagement data (short or self-paced courses) reduces reliability.",
        ],
        "responsible_ai_note": (
            "This system is a decision-support tool. It does not replace human judgement. "
            "A risk flag indicates a student who may benefit from timely support and should "
            "be reviewed by an educator or advisor."
        ),
    }
    (model_dir / "model_card.json").write_text(json_dumps(card, indent=2), encoding="utf-8")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train the HATF early-warning model.")
    parser.add_argument("--config", default="base.yaml", help="Config name or path.")
    parser.add_argument(
        "--fairness-lambda",
        type=float,
        default=None,
        help="Override training.fairness_lambda (used by the fairness ablation script).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.fairness_lambda is not None:
        config.training.fairness_lambda = args.fairness_lambda
    if args.epochs is not None:
        config.training.epochs = args.epochs

    train_model(config)


if __name__ == "__main__":
    main()
