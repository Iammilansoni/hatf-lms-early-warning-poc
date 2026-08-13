"""Produce the small, human-readable artifacts that get committed to the repo.

Anyone browsing this project on GitHub should be able to read a real explanation
and see a real attention map without installing anything, so this script writes:

    artifacts/explanations/sample_explanation.json   one full explanation payload
    artifacts/explanations/demo_students.json        the demo cohort, summarised
    artifacts/plots/attention_example.png            the attention timeline

Every value in them is produced by the trained model at run time.

Run from the project root::

    python -m scripts.generate_sample_outputs --config demo.yaml
"""

from __future__ import annotations

import argparse

from src.models.explain import explain_student, save_attention_plot
from src.models.predict import HATFPredictor
from src.utils.config import abs_path, load_config
from src.utils.json_io import dumps as json_dumps
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Generate sample explanation artifacts.")
    parser.add_argument("--config", default="demo.yaml", help="Config name or path.")
    parser.add_argument(
        "--student",
        default=None,
        help="Student to feature. Defaults to the first high-risk demo student.",
    )
    parser.add_argument("--week", type=int, default=None, help="Week to explain. Defaults to mid-course.")
    args = parser.parse_args()

    config = load_config(args.config)
    config.ensure_dirs()
    predictor = HATFPredictor.load(config)

    demo_ids = list(predictor.dataset.metadata.get("demo_student_ids", []))
    student_id = args.student or next(
        (sid for sid in demo_ids if "high" in sid), predictor.student_ids[0]
    )
    week = args.week or min(predictor.min_week + 3, predictor.num_weeks)

    explanation = explain_student(predictor, student_id, week)
    explanations_dir = abs_path(config.paths.explanations_dir)
    (explanations_dir / "sample_explanation.json").write_text(
        json_dumps(explanation, indent=2), encoding="utf-8"
    )
    LOGGER.info("Wrote sample explanation for %s at week %d", student_id, week)

    attention = predictor.attention_weights(student_id, week)
    save_attention_plot(
        attention,
        student_id,
        week,
        abs_path(config.paths.plots_dir) / "attention_example.png",
        risk_probability=explanation["risk_probability"],
    )
    LOGGER.info("Wrote attention plot to %s", abs_path(config.paths.plots_dir))

    # A compact summary of the demo cohort: useful in the README and as a check
    # that the named students really do land in the bands their names suggest.
    summary = []
    for sid in demo_ids:
        trajectory = predictor.trajectory(sid)
        context = predictor.student_context(sid)
        final = trajectory[-1]
        summary.append(
            {
                "student_id": sid,
                "split": context["split"],
                "actual_outcome": "dropout" if context["final_dropout"] else "retained",
                "risk_at_earliest_week": {
                    "week": trajectory[0].week,
                    "risk_probability": round(trajectory[0].risk_probability, 4),
                    "risk_level": trajectory[0].risk_level,
                },
                "risk_at_final_week": {
                    "week": final.week,
                    "risk_probability": round(final.risk_probability, 4),
                    "risk_level": final.risk_level,
                    "confidence_score": round(final.confidence_score, 4),
                    "requires_human_review": final.requires_human_review,
                },
                "trajectory": [round(r.risk_probability, 4) for r in trajectory],
            }
        )

    (explanations_dir / "demo_students.json").write_text(
        json_dumps(
            {
                "profile": config.profile,
                "note": (
                    "Demo students are generated from the same simulator as everyone else; only "
                    "their behavioural archetype is fixed. The risk scores below are real model "
                    "output on held-out students."
                ),
                "decision_threshold": round(predictor.decision_threshold, 4),
                "students": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("Summarised %d demo students", len(summary))

    for item in summary:
        LOGGER.info(
            "  %-26s week %d: %5.1f%% (%s) -> week %d: %5.1f%% (%s) | actual: %s",
            item["student_id"],
            item["risk_at_earliest_week"]["week"],
            100 * item["risk_at_earliest_week"]["risk_probability"],
            item["risk_at_earliest_week"]["risk_level"],
            item["risk_at_final_week"]["week"],
            100 * item["risk_at_final_week"]["risk_probability"],
            item["risk_at_final_week"]["risk_level"],
            item["actual_outcome"],
        )


if __name__ == "__main__":
    main()
