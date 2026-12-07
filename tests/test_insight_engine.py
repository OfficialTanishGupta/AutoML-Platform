import pandas as pd
import pytest

from src.insights.insight_engine import generate_insights


def test_classification_insights():
    metrics = {
        "accuracy": 0.90,
        "precision": 0.88,
        "recall": 0.85,
        "f1": 0.86,
    }

    result = generate_insights("classification", metrics)

    assert isinstance(result, list)
    assert len(result) >= 4
    assert any("Accuracy" in insight for insight in result)
    assert any("Precision" in insight for insight in result)


def test_regression_insights():
    metrics = {
        "mae": 2.5,
        "mse": 9.0,
        "rmse": 3.0,
        "r2": 0.82,
    }

    result = generate_insights("regression", metrics)

    assert any("MAE" in insight for insight in result)
    assert any("RMSE" in insight for insight in result)
    assert any("82.00%" in insight for insight in result)


def test_negative_r2_insight():
    result = generate_insights(
        "regression",
        {"r2": -0.25},
    )

    assert any("worse than a baseline" in insight for insight in result)


def test_feature_importance_insights():
    importance = pd.DataFrame(
        {
            "feature": ["age", "income", "tenure"],
            "importance_mean": [0.25, 0.15, 0.05],
            "importance_std": [0.02, 0.01, 0.01],
        }
    )

    result = generate_insights(
        "classification",
        {"accuracy": 0.90},
        feature_importance=importance,
    )

    assert any("age" in insight for insight in result)
    assert any("income" in insight for insight in result)
    assert any("causation" in insight for insight in result)


def test_top_n_feature_limit():
    importance = pd.DataFrame(
        {
            "feature": ["age", "income", "tenure"],
            "importance_mean": [0.25, 0.15, 0.05],
        }
    )

    result = generate_insights(
        "classification",
        {"accuracy": 0.90},
        feature_importance=importance,
        top_n=2,
    )

    feature_insight = next(
        insight for insight in result if "most influential features" in insight
    )

    assert "age" in feature_insight
    assert "income" in feature_insight
    assert "tenure" not in feature_insight


def test_negative_feature_importance():
    importance = pd.DataFrame(
        {
            "feature": ["age", "income"],
            "importance_mean": [0.20, -0.05],
        }
    )

    result = generate_insights(
        "classification",
        {"accuracy": 0.90},
        feature_importance=importance,
    )

    assert any("negative permutation importance" in insight for insight in result)


def test_invalid_task_type():
    with pytest.raises(ValueError, match="Unsupported task type"):
        generate_insights("clustering", {"accuracy": 0.90})


def test_empty_metrics():
    with pytest.raises(ValueError, match="non-empty dictionary"):
        generate_insights("classification", {})


def test_invalid_top_n():
    with pytest.raises(ValueError, match="positive integer"):
        generate_insights(
            "classification",
            {"accuracy": 0.90},
            top_n=0,
        )


def test_invalid_feature_importance():
    with pytest.raises(ValueError, match="must contain"):
        generate_insights(
            "classification",
            {"accuracy": 0.90},
            feature_importance=pd.DataFrame(
                {
                    "name": ["age"],
                    "score": [0.20],
                }
            ),
        )


def test_invalid_metric_value():
    with pytest.raises(ValueError, match="valid number"):
        generate_insights(
            "classification",
            {"accuracy": "invalid"},
        )
