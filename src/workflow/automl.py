import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.models.task_detector import detect_task_type
from src.models.trainer import train_model
from src.evaluation.comparator import compare_models
from src.models.persistence import save_model


def run_automl(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    model_path: str | Path | None = None,
) -> dict:
    """Run the complete automated machine learning workflow."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    if df[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if X.empty:
        raise ValueError("Dataset must contain at least one feature.")

    task_type = detect_task_type(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if task_type == "classification" else None,
    )

    comparison = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        task_type,
    )

    best_model_name = comparison.iloc[0]["model"]

    best_model = train_model(
        X_train,
        y_train,
        task_type,
        best_model_name,
    )

    metrics = comparison.iloc[0].drop(labels=["rank", "model"]).to_dict()

    predictions = best_model.predict(X_test)

    if model_path is not None:
        save_model(best_model, model_path)

    return {
        "task_type": task_type,
        "comparison": comparison,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "metrics": metrics,
        "predictions": predictions,
        "test_features": X_test,
        "test_target": y_test,
    }
