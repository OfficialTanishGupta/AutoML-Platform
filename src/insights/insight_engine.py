from numbers import Real

import pandas as pd
import math


def generate_insights(
    task_type: str,
    metrics: dict,
    feature_importance: pd.DataFrame | None = None,
    top_n: int = 5,
) -> list[str]:
    """Generate business-friendly insights from model results."""

    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type.")

    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Metrics must be a non-empty dictionary.")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    validated_metrics = {}

    for name, value in metrics.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"Metric '{name}' must be a valid number.")

        validated_metrics[name.lower()] = float(value)

    insights = []

    if task_type == "classification":

        metric_descriptions = {
            "accuracy": "Accuracy measures the proportion of correct predictions.",
            "precision": "Precision measures how reliable positive predictions are.",
            "weighted_precision": "Weighted precision measures the reliability of positive predictions across classes.",
            "recall": "Recall measures how many actual positive cases are identified.",
            "weighted_recall": "Weighted recall measures how effectively the model identifies cases across classes.",
            "f1": "F1-score balances precision and recall.",
            "f1_score": "F1-score balances precision and recall.",
            "weighted_f1": "Weighted F1-score balances precision and recall across classes.",
        }

        for metric, description in metric_descriptions.items():
            if metric in validated_metrics:
                insights.append(
                    f"{description} Score: " f"{validated_metrics[metric]:.4f}."
                )

    else:

        if "mae" in validated_metrics:
            insights.append(
                f"The model's average absolute prediction error "
                f"(MAE) is {validated_metrics['mae']:.4f}."
            )

        if "rmse" in validated_metrics:
            insights.append(
                f"RMSE is {validated_metrics['rmse']:.4f}. "
                "It penalizes larger prediction errors more heavily."
            )

        if "r2" in validated_metrics:
            r2 = validated_metrics["r2"]

            if r2 < 0:
                insights.append(
                    f"The R2 score is {r2:.4f}. "
                    "The model performs worse than a baseline "
                    "that predicts the target mean on this test set."
                )
            else:
                insights.append(
                    f"The model explains approximately "
                    f"{r2 * 100:.2f}% of the target variance "
                    "on the test dataset."
                )

    if feature_importance is not None:

        if not isinstance(feature_importance, pd.DataFrame):
            raise TypeError("Feature importance must be a pandas DataFrame.")

        required_columns = {"feature", "importance_mean"}

        if not required_columns.issubset(feature_importance.columns):
            raise ValueError(
                "Feature importance must contain "
                "'feature' and 'importance_mean' columns."
            )

        if not feature_importance.empty:

            importance = feature_importance.copy()

            importance["importance_mean"] = pd.to_numeric(
                importance["importance_mean"],
                errors="raise",
            )

            if (
                not importance["importance_mean"]
                .map(lambda value: pd.notna(value) and abs(value) != float("inf"))
                .all()
            ):
                raise ValueError("Feature importance contains invalid values.")

            importance = importance.sort_values(
                "importance_mean",
                ascending=False,
            )

            top_features = importance.head(top_n)

            names = ", ".join(str(feature) for feature in top_features["feature"])

            insights.append(
                f"The most influential features in this evaluation are: " f"{names}."
            )

            negative_count = (importance["importance_mean"] < 0).sum()

            if negative_count:
                insights.append(
                    f"{negative_count} feature(s) have negative permutation "
                    "importance. Shuffling these features improved the "
                    "evaluation score, so their positive contribution "
                    "was not demonstrated in this evaluation."
                )

    if not insights:
        insights.append(
            "No supported metrics or feature importance values "
            "were available to generate insights."
        )

    (
        insights.append(
            "Feature importance indicates predictive contribution, " "not causation."
        )
        if feature_importance is not None and not feature_importance.empty
        else None
    )

    return insights
