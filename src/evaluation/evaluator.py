
import numpy as np
import pandas as pd

from pandas.api.types import is_numeric_dtype

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str,
) -> dict[str, float]:
    """Evaluate a trained model using test data."""

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a pandas Series.")

    if X_test.empty or y_test.empty:
        raise ValueError("Test data cannot be empty.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "Test features and target must have equal row counts."
        )

    if y_test.isna().any():
        raise ValueError("Test target contains missing values.")

    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "Unsupported task type. Use 'classification' or 'regression'."
        )

    if task_type == "regression" and not is_numeric_dtype(y_test.dtype):
        raise ValueError("Regression target must contain numeric values.")

    predictions = model.predict(X_test)

    if task_type == "classification":
        return {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

    mse = mean_squared_error(y_test, predictions)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(model.score(X_test, y_test)),
    }
