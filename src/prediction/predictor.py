
import pandas as pd

from sklearn.pipeline import Pipeline


def predict_new_data(
    model: Pipeline,
    new_data: pd.DataFrame,
    task_type: str,
) -> pd.DataFrame:
    """Generate predictions for new, unseen records."""

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if new_data.empty:
        raise ValueError("Input data is empty.")

    if new_data.columns.duplicated().any():
        raise ValueError("Input data contains duplicate column names.")

    if any(str(column).strip() == "" for column in new_data.columns):
        raise ValueError("Input data contains empty column names.")

    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "Unsupported task type. Use 'classification' or 'regression'."
        )

    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a trained sklearn Pipeline.")

    expected_columns = list(model.feature_names_in_)
    received_columns = list(new_data.columns)

    missing_columns = [
        column for column in expected_columns
        if column not in received_columns
    ]

    extra_columns = [
        column for column in received_columns
        if column not in expected_columns
    ]

    if missing_columns or extra_columns:
        raise ValueError(
            f"Input columns do not match training features. "
            f"Missing: {missing_columns}. Extra: {extra_columns}."
        )

    # Match the feature order used during training.
    new_data = new_data[expected_columns]

    predictions = model.predict(new_data)

    results = pd.DataFrame({
        "prediction": predictions,
    })

    if task_type == "classification" and hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(new_data)
        results["confidence"] = probabilities.max(axis=1)

    return results
