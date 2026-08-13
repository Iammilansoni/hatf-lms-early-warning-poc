"""Measure what the fairness regulariser actually costs and buys.

Trains the same model twice - once with ``training.fairness_lambda = 0`` and once
with the configured value - and writes the comparison to
``artifacts/fairness/fairness_ablation.json``.

Claiming a model is "fairness-aware" without this number is not worth much, so
the number is measured, published, and allowed to be disappointing.

Run from the project root::

    python -m scripts.run_fairness_ablation --config demo.yaml
"""

from __future__ import annotations

import argparse
import shutil

from src.models.train import train_model
from src.utils.config import abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def _summarise(run: dict) -> dict[str, object]:
    pooled = run["overall_metrics"]["pooled_all_weeks"]
    fairness = run["fairness_report"]
    return {
        "auc_roc": pooled["auc_roc"],
        "f1_score": pooled["f1_score"],
        "precision": pooled["precision"],
        "recall": pooled["recall"],
        "decision_threshold": run["overall_metrics"]["decision_threshold"],
        "worst_demographic_parity_difference": fairness["summary"][
            "worst_demographic_parity_difference"
        ],
        "worst_equalized_odds_difference": fairness["summary"]["worst_equalized_odds_difference"],
        "per_attribute_parity_difference": {
            name: report["demographic_parity_difference"]
            for name, report in fairness["attributes"].items()
        },
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Fairness regulariser ablation.")
    parser.add_argument("--config", default="demo.yaml", help="Config name or path.")
    args = parser.parse_args()

    config = load_config(args.config)
    configured_lambda = config.training.fairness_lambda
    model_dir = abs_path(config.paths.model_dir)

    LOGGER.info("Run 1/2: baseline (fairness_lambda = 0.0)")
    config.training.fairness_lambda = 0.0
    baseline = train_model(config)
    # Preserve the baseline checkpoint before the second run overwrites it.
    shutil.copyfile(model_dir / "model.pt", model_dir / "model_baseline_no_fairness.pt")

    LOGGER.info("Run 2/2: fairness-regularised (fairness_lambda = %s)", configured_lambda)
    config.training.fairness_lambda = configured_lambda
    regularised = train_model(config)

    comparison = {
        "profile": config.profile,
        "seed": config.seed,
        "note": (
            "Both runs use identical data, splits and seeds; only training.fairness_lambda "
            "differs. The regularised run is the checkpoint shipped in artifacts/model/model.pt."
        ),
        "baseline_lambda_0": _summarise(baseline),
        "regularised": {"fairness_lambda": configured_lambda, **_summarise(regularised)},
        "delta": {
            "auc_roc": _summarise(regularised)["auc_roc"] - _summarise(baseline)["auc_roc"],
            "f1_score": _summarise(regularised)["f1_score"] - _summarise(baseline)["f1_score"],
            "worst_demographic_parity_difference": (
                _summarise(regularised)["worst_demographic_parity_difference"]
                - _summarise(baseline)["worst_demographic_parity_difference"]
            ),
        },
    }

    output = abs_path(config.paths.fairness_dir) / "fairness_ablation.json"
    output.write_text(json_dumps(comparison, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", output)
    LOGGER.info(
        "F1 %.4f -> %.4f | worst parity gap %.4f -> %.4f",
        comparison["baseline_lambda_0"]["f1_score"],
        comparison["regularised"]["f1_score"],
        comparison["baseline_lambda_0"]["worst_demographic_parity_difference"],
        comparison["regularised"]["worst_demographic_parity_difference"],
    )


if __name__ == "__main__":
    main()
