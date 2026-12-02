import pandas as pd

from src.models.trainer import train_model
from src.evaluation.evaluator import evaluate_model

DEFAULT_MODELS = {
    "classification": [
        "logistic_regression",
        "random_forest",
    ],
    "regression": [
        "linear_regression",
        "random_forest",
    ],
}


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str,
    model_names: list[str] | None = None,
) -> pd.DataFrame:
    """Train, evaluate, and rank multiple candidate models."""

    if task_type not in DEFAULT_MODELS:
        raise ValueError("Unsupported task type. Use 'classification' or 'regression'.")

    if model_names is None:
        model_names = DEFAULT_MODELS[task_type]

    if not model_names:
        raise ValueError("At least one model must be provided.")

    if len(model_names) != len(set(model_names)):
        raise ValueError("Duplicate model names are not allowed.")

    results = []

    for model_name in model_names:
        model = train_model(
            X_train,
            y_train,
            task_type,
            model_name,
        )

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            task_type,
        )

        results.append(
            {
                "model": model_name,
                **metrics,
            }
        )

    comparison = pd.DataFrame(results)

    ranking_metric = "f1_score" if task_type == "classification" else "rmse"

    comparison = comparison.sort_values(
        by=ranking_metric,
        ascending=(task_type == "regression"),
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        range(1, len(comparison) + 1),
    )

    return comparison
