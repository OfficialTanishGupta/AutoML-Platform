import math

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def explain_prediction(
    model: Pipeline,
    input_data: pd.DataFrame,
    task_type: str,
    top_n: int = 5,
) -> dict:
    """Explain an individual prediction using feature perturbation."""

    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a sklearn Pipeline.")

    check_is_fitted(model)

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if len(input_data) != 1:
        raise ValueError("Input data must contain exactly one record.")

    if input_data.empty:
        raise ValueError("Input data is empty.")

    if input_data.columns.duplicated().any():
        raise ValueError("Input data contains duplicate columns.")

    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type.")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model must be fitted using a DataFrame with feature names.")

    expected_columns = list(model.feature_names_in_)

    if set(input_data.columns) != set(expected_columns):
        raise ValueError("Input columns do not match training features.")

    input_data = input_data[expected_columns].copy()

    prediction = model.predict(input_data)[0]

    result = {
        "prediction": prediction,
        "task_type": task_type,
    }

    if task_type == "classification":
        if not hasattr(model, "predict_proba"):
            raise ValueError("Classification model must support predict_proba.")

        probabilities = model.predict_proba(input_data)[0]
        classes = model.classes_

        confidence = float(max(probabilities))

        result["confidence"] = confidence
        result["class_probabilities"] = {
            str(label): float(probability)
            for label, probability in zip(classes, probabilities)
        }

        result["summary"] = (
            f"The model predicts '{prediction}' " f"with {confidence:.2%} confidence."
        )

        baseline = float(probabilities[list(classes).index(prediction)])

    else:
        result["summary"] = f"The predicted numerical value is {float(prediction):.4f}."

        baseline = float(prediction)

    contributions = []

    for feature in expected_columns:
        modified_data = input_data.copy()
        value = modified_data.iloc[0][feature]

        if pd.isna(value):
            continue

        if pd.api.types.is_bool_dtype(input_data[feature]):
            modified_data.at[modified_data.index[0], feature] = not bool(value)

        elif pd.api.types.is_numeric_dtype(input_data[feature]):
            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                continue

            modified_value = numeric_value + max(
                abs(numeric_value) * 0.1,
                1.0,
            )

            modified_data[feature] = modified_data[feature].astype(float)
            modified_data.at[modified_data.index[0], feature] = modified_value

        else:
            continue

        if task_type == "classification":
            probabilities = model.predict_proba(modified_data)[0]

            modified_prediction = float(
                probabilities[list(model.classes_).index(prediction)]
            )
        else:
            modified_prediction = float(model.predict(modified_data)[0])

        contributions.append(
            {
                "feature": feature,
                "original_value": value,
                "prediction_change": modified_prediction - baseline,
            }
        )

    contributions.sort(
        key=lambda item: abs(item["prediction_change"]),
        reverse=True,
    )

    result["feature_effects"] = contributions[:top_n]

    result["explanation"] = [
        (
            f"Changing '{item['feature']}' from "
            f"{item['original_value']} changed the "
            f"prediction by {item['prediction_change']:.4f} "
            f"in this perturbation test."
        )
        for item in contributions[:top_n]
    ]

    return result
