"""Predict an employee's Skill_Gap with the saved Random Forest model.

Example:
    python predict_skill_gap.py --demo

Or provide all inputs explicitly:
    python predict_skill_gap.py --Python 4 --SQL 6 --Communication 7 \
        --Problem_Solving 5 --Machine_Learning 3 --Git 6 --Cloud 2 \
        --JavaScript 5 --Tasks_Completed 30 --Tasks_Delayed 4 \
        --Projects_Completed 3 --Attendance_Percent 88 --Performance_Score 62
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


MODEL_PATH = Path("artifacts/skill_gap_random_forest.joblib")
FEATURE_COLUMNS = [
    "Python",
    "SQL",
    "Communication",
    "Problem_Solving",
    "Machine_Learning",
    "Git",
    "Cloud",
    "JavaScript",
    "Tasks_Completed",
    "Tasks_Delayed",
    "Projects_Completed",
    "Attendance_Percent",
    "Performance_Score",
]
SKILL_COLUMNS = FEATURE_COLUMNS[:8]

# This is a transparent recommendation layer. These values are never passed to
# the classifier. High is the modal historical priority for every Skill_Gap
# class in the supplied dataset; it can later be replaced by a separately
# validated priority model or business policy.
RECOMMENDATIONS = {
    "Cloud": {
        "recommended_training": "Cloud Computing Fundamentals",
        "training_priority": "High",
    },
    "Communication": {
        "recommended_training": "Professional Communication",
        "training_priority": "High",
    },
    "Git": {
        "recommended_training": "Git and Version Control",
        "training_priority": "High",
    },
    "JavaScript": {
        "recommended_training": "JavaScript and Web Development",
        "training_priority": "High",
    },
    "Machine_Learning": {
        "recommended_training": "Machine Learning Fundamentals",
        "training_priority": "High",
    },
    "Problem_Solving": {
        "recommended_training": "Problem Solving and Algorithms",
        "training_priority": "High",
    },
    "Python": {
        "recommended_training": "Python Programming",
        "training_priority": "High",
    },
    "SQL": {
        "recommended_training": "Advanced SQL and Database Management",
        "training_priority": "High",
    },
}

DEMO_EMPLOYEE = {
    "Python": 4,
    "SQL": 6,
    "Communication": 7,
    "Problem_Solving": 5,
    "Machine_Learning": 3,
    "Git": 6,
    "Cloud": 2,
    "JavaScript": 5,
    "Tasks_Completed": 30,
    "Tasks_Delayed": 4,
    "Projects_Completed": 3,
    "Attendance_Percent": 88,
    "Performance_Score": 62,
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for all 13 model inputs."""
    parser = argparse.ArgumentParser(description="Predict an employee's skill gap.")
    parser.add_argument("--demo", action="store_true", help="Run with built-in sample employee data.")
    for feature in FEATURE_COLUMNS:
        parser.add_argument(f"--{feature}", type=float, help=f"Value for {feature}.")
    return parser


def validate_employee_data(employee: dict[str, float]) -> None:
    """Validate ratings and practical ranges before model inference."""
    missing = [feature for feature in FEATURE_COLUMNS if employee.get(feature) is None]
    if missing:
        raise ValueError("Missing required inputs: " + ", ".join(missing))

    for skill in SKILL_COLUMNS:
        value = employee[skill]
        if not 1 <= value <= 10:
            raise ValueError(f"{skill} must be between 1 and 10; received {value}.")

    if not 0 <= employee["Attendance_Percent"] <= 100:
        raise ValueError(
            "Attendance_Percent must be between 0 and 100; "
            f"received {employee['Attendance_Percent']}."
        )
    if not 0 <= employee["Performance_Score"] <= 100:
        raise ValueError(
            "Performance_Score must be between 0 and 100; "
            f"received {employee['Performance_Score']}."
        )
    for count_feature in ["Tasks_Completed", "Tasks_Delayed", "Projects_Completed"]:
        value = employee[count_feature]
        if not 0 <= value <= 10000:
            raise ValueError(
                f"{count_feature} must be a non-negative value up to 10000; received {value}."
            )


def load_model_bundle() -> dict[str, Any]:
    """Load the saved bundle and ensure it has the expected prediction schema."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH.resolve()}. Run train_skill_gap_model.py first."
        )
    bundle = joblib.load(MODEL_PATH)
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Saved model feature schema does not match the prediction script.")
    if not hasattr(bundle.get("model"), "predict"):
        raise ValueError("Saved model bundle does not contain a valid prediction model.")
    # The model was trained with all CPU cores. Single-worker inference avoids
    # noisy nested-parallelism warnings in command-line use without changing
    # any learned trees or saved model parameters.
    if hasattr(bundle["model"], "n_jobs"):
        bundle["model"].n_jobs = 1
    return bundle


def weakest_skills(employee: dict[str, float]) -> tuple[float, list[str]]:
    """Return the lowest rating and all skills tied at that rating."""
    lowest_rating = min(employee[skill] for skill in SKILL_COLUMNS)
    return lowest_rating, [skill for skill in SKILL_COLUMNS if employee[skill] == lowest_rating]


def predict(employee: dict[str, float]) -> dict[str, Any]:
    """Validate inputs, predict the gap, and add fixed recommendations."""
    validate_employee_data(employee)
    bundle = load_model_bundle()
    model = bundle["model"]
    employee_frame = pd.DataFrame([employee], columns=FEATURE_COLUMNS)
    predicted_gap = model.predict(employee_frame)[0]
    recommendation = RECOMMENDATIONS[predicted_gap]
    lowest_rating, weak_skills = weakest_skills(employee)

    probabilities: list[tuple[str, float]] = []
    if hasattr(model, "predict_proba"):
        probabilities = sorted(
            zip(model.classes_, model.predict_proba(employee_frame)[0]),
            key=lambda item: item[1],
            reverse=True,
        )

    return {
        "predicted_gap": predicted_gap,
        "recommended_training": recommendation["recommended_training"],
        "training_priority": recommendation["training_priority"],
        "weakest_skill_rating": lowest_rating,
        "weakest_skills": weak_skills,
        "probabilities": probabilities,
    }


def display_result(employee: dict[str, float], result: dict[str, Any]) -> None:
    """Print a readable employee summary, prediction, and recommendations."""
    print("\nEmployee skill ratings")
    print("-" * 24)
    for skill in SKILL_COLUMNS:
        print(f"{skill.replace('_', ' '):<20}: {employee[skill]:g}/10")

    print("\nWeakest entered skill(s)")
    print("-" * 24)
    print(f"Rating {result['weakest_skill_rating']:g}/10: {', '.join(result['weakest_skills'])}")

    print("\nPrediction and recommendation")
    print("-" * 29)
    print(f"Predicted skill gap   : {result['predicted_gap']}")
    print(f"Recommended training  : {result['recommended_training']}")
    print(f"Training priority     : {result['training_priority']}")

    if result["probabilities"]:
        print("\nPrediction probabilities")
        print("-" * 26)
        for skill_gap, probability in result["probabilities"]:
            print(f"{skill_gap:<20}: {probability:.2%}")


def main() -> None:
    args = build_parser().parse_args()
    supplied_values = {feature: getattr(args, feature) for feature in FEATURE_COLUMNS}
    if args.demo:
        if any(value is not None for value in supplied_values.values()):
            raise ValueError("Use either --demo or the 13 individual feature arguments, not both.")
        employee = DEMO_EMPLOYEE.copy()
    else:
        employee = supplied_values

    result = predict(employee)
    display_result(employee, result)


if __name__ == "__main__":
    main()
