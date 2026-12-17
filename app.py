"""Flask web interface for the saved Skill Gap AI prediction model."""

from __future__ import annotations

from typing import Any

from flask import Flask, render_template, request

from predict_skill_gap import FEATURE_COLUMNS, SKILL_COLUMNS, predict


app = Flask(__name__)

SKILL_INPUTS = [
    {"name": name, "label": name.replace("_", " "), "min": 1, "max": 10, "step": 1}
    for name in SKILL_COLUMNS
]
PERFORMANCE_INPUTS = [
    {
        "name": "Tasks_Completed",
        "label": "Tasks Completed",
        "help": "Non-negative count",
        "min": 0,
        "max": 10000,
        "step": 1,
    },
    {
        "name": "Tasks_Delayed",
        "label": "Tasks Delayed",
        "help": "Non-negative count",
        "min": 0,
        "max": 10000,
        "step": 1,
    },
    {
        "name": "Projects_Completed",
        "label": "Projects Completed",
        "help": "Non-negative count",
        "min": 0,
        "max": 10000,
        "step": 1,
    },
    {
        "name": "Attendance_Percent",
        "label": "Attendance (%)",
        "help": "0 to 100",
        "min": 0,
        "max": 100,
        "step": 0.1,
    },
    {
        "name": "Performance_Score",
        "label": "Performance Score",
        "help": "0 to 100",
        "min": 0,
        "max": 100,
        "step": 0.1,
    },
]
DEFAULT_VALUES = {
    "Python": 5,
    "SQL": 5,
    "Communication": 5,
    "Problem_Solving": 5,
    "Machine_Learning": 5,
    "Git": 5,
    "Cloud": 5,
    "JavaScript": 5,
    "Tasks_Completed": 30,
    "Tasks_Delayed": 3,
    "Projects_Completed": 3,
    "Attendance_Percent": 85,
    "Performance_Score": 65,
}


def read_employee_form() -> tuple[dict[str, float], dict[str, str]]:
    """Parse submitted values while retaining entered text for helpful errors."""
    form_values = {feature: request.form.get(feature, "").strip() for feature in FEATURE_COLUMNS}
    employee: dict[str, float] = {}
    for feature, value in form_values.items():
        if not value:
            raise ValueError(f"{feature.replace('_', ' ')} is required.")
        try:
            employee[feature] = float(value)
        except ValueError as error:
            raise ValueError(f"{feature.replace('_', ' ')} must be a number.") from error
    return employee, form_values


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    """Render the form and, after validation, its prediction result."""
    form_values: dict[str, Any] = DEFAULT_VALUES.copy()
    result = None
    error = None

    if request.method == "POST":
        try:
            employee, form_values = read_employee_form()
            result = predict(employee)
            result["employee"] = employee
            result["skill_scores"] = [
                {
                    "name": skill,
                    "label": skill.replace("_", " "),
                    "value": employee[skill],
                    "is_weakest": skill in result["weakest_skills"],
                }
                for skill in SKILL_COLUMNS
            ]
        except (ValueError, FileNotFoundError) as exception:
            error = str(exception)

    return render_template(
        "index.html",
        skill_inputs=SKILL_INPUTS,
        performance_inputs=PERFORMANCE_INPUTS,
        form_values=form_values,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
