"""Train and evaluate a leakage-safe multiclass Skill Gap classifier.

The script preserves the source CSV and writes generated artefacts to
``artifacts/``. It deliberately excludes Employee_ID, Training_Priority,
Recommended_Training, and Role from model inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATASET_PATH = Path("skill_gap_ai_dataset_2000_15_roles.csv")
ARTIFACTS_DIR = Path("artifacts")
TARGET_COLUMN = "Skill_Gap"
FEATURE_COLUMNS = [
    "Python", "SQL", "Communication", "Problem_Solving", "Machine_Learning",
    "Git", "Cloud", "JavaScript", "Tasks_Completed", "Tasks_Delayed",
    "Projects_Completed", "Attendance_Percent", "Performance_Score",
]
EXCLUDED_COLUMNS = ["Employee_ID", "Role", "Training_Priority", "Recommended_Training"]


def validate_data(data: pd.DataFrame) -> None:
    """Fail early if the CSV does not match the expected, clean schema."""
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN] + EXCLUDED_COLUMNS)
    missing_columns = sorted(required - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    missing_values = data[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()
    if missing_values.any():
        raise ValueError(f"Missing values in model data: {missing_values[missing_values > 0].to_dict()}")
    if data.duplicated().any():
        raise ValueError("Exact duplicate rows found; remove them before training.")
    non_numeric = data[FEATURE_COLUMNS].select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Expected numeric features, but found: {non_numeric}")


def calculate_metrics(y_true: pd.Series, y_pred: Any) -> dict[str, float]:
    """Return requested balanced and overall classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def evaluate_model(name: str, model: Any, x_test: pd.DataFrame, y_test: pd.Series, labels: list[str]) -> dict[str, Any]:
    """Evaluate one fitted model on the untouched test set."""
    predictions = model.predict(x_test)
    metrics = calculate_metrics(y_test, predictions)
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    print(f"\n{'=' * 64}\n{name}\n{'=' * 64}")
    for metric_name, value in metrics.items():
        print(f"{metric_name.replace('_', ' ').title():<20}: {value:.4f}")
    print("\nPer-class classification report:")
    print(classification_report(y_test, predictions, labels=labels, zero_division=0))
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(matrix)
    return {"metrics": metrics, "classification_report": report, "confusion_matrix": matrix.tolist()}


def json_default(value: Any) -> Any:
    """Convert NumPy scalar values emitted by scikit-learn for JSON output."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH.resolve()}")
    data = pd.read_csv(DATASET_PATH)
    validate_data(data)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    x, y = data[FEATURE_COLUMNS].copy(), data[TARGET_COLUMN].copy()
    labels = sorted(y.unique().tolist())
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print("Dataset validation passed.")
    print(f"Rows: {len(data)} | Features: {len(FEATURE_COLUMNS)}")
    print(f"Training rows: {len(x_train)} | Test rows: {len(x_test)}")
    print(f"Class labels: {', '.join(labels)}")

    dummy_model = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    decision_tree = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=RANDOM_STATE).fit(x_train, y_train)

    # Macro F1 treats every Skill_Gap class equally. Balanced class weights
    # reduce bias against relatively rare labels such as Machine_Learning.
    random_forest = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    parameter_distributions = {
        "n_estimators": [250, 400, 550], "max_depth": [None, 8, 12, 16],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.7], "class_weight": ["balanced", "balanced_subsample"],
    }
    random_search = RandomizedSearchCV(
        estimator=random_forest, param_distributions=parameter_distributions, n_iter=20,
        scoring="f1_macro", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1, random_state=RANDOM_STATE, refit=True, verbose=1,
    ).fit(x_train, y_train)
    best_random_forest = random_search.best_estimator_
    print(f"\nBest Random Forest cross-validation macro F1: {random_search.best_score_:.4f}")
    print(f"Best Random Forest parameters: {random_search.best_params_}")

    results = {
        "DummyClassifier": evaluate_model("DummyClassifier (most frequent class)", dummy_model, x_test, y_test, labels),
        "DecisionTreeClassifier": evaluate_model("DecisionTreeClassifier", decision_tree, x_test, y_test, labels),
        "RandomForestClassifier": evaluate_model("Tuned RandomForestClassifier", best_random_forest, x_test, y_test, labels),
    }
    importances = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": best_random_forest.feature_importances_}).sort_values("importance", ascending=False)
    importances.to_csv(ARTIFACTS_DIR / "random_forest_feature_importance.csv", index=False)
    print("\nRandom Forest feature importance:")
    print(importances.to_string(index=False))
    pd.DataFrame(results["RandomForestClassifier"]["confusion_matrix"], index=labels, columns=labels).to_csv(ARTIFACTS_DIR / "random_forest_confusion_matrix.csv")

    model_path = ARTIFACTS_DIR / "skill_gap_random_forest.joblib"
    joblib.dump({
        "model": best_random_forest, "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN, "excluded_columns": EXCLUDED_COLUMNS,
        "class_labels": labels, "cv_macro_f1": random_search.best_score_,
        "best_parameters": random_search.best_params_,
    }, model_path)
    summary = {
        "dataset": {"path": str(DATASET_PATH), "rows": len(data), "feature_count": len(FEATURE_COLUMNS), "train_rows": len(x_train), "test_rows": len(x_test)},
        "random_forest_cv_macro_f1": random_search.best_score_, "random_forest_best_parameters": random_search.best_params_,
        "test_results": results,
        "artifacts": {"trained_model": str(model_path), "feature_importance": str(ARTIFACTS_DIR / "random_forest_feature_importance.csv"), "confusion_matrix": str(ARTIFACTS_DIR / "random_forest_confusion_matrix.csv")},
    }
    with (ARTIFACTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=json_default)
    print(f"\nSaved trained model: {model_path.resolve()}")
    print(f"Saved metrics: {(ARTIFACTS_DIR / 'model_metrics.json').resolve()}")


if __name__ == "__main__":
    main()
