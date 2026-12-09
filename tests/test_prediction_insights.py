import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.insights.prediction_insights import explain_prediction


@pytest.fixture
def classification_model():
    X, y = make_classification(
        n_samples=100,
        n_features=3,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    X = pd.DataFrame(X, columns=["age", "income", "score"])

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )

    model.fit(X, y)
    return model


@pytest.fixture
def regression_model():
    generated = make_regression(
        n_samples=100,
        n_features=3,
        n_informative=3,
        noise=5,
        random_state=42,
    )

    X = pd.DataFrame(
        generated[0],
        columns=["area", "bedrooms", "age"],
    )
    y = generated[1]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )

    model.fit(X, y)
    return model


def test_classification_prediction_explanation(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "score": [0.5],
        }
    )

    result = explain_prediction(classification_model, data, "classification")

    assert result["task_type"] == "classification"
    assert result["prediction"] in classification_model.classes_
    assert 0 <= result["confidence"] <= 1
    assert "summary" in result
    assert "class_probabilities" in result


def test_classification_feature_effects(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "score": [0.5],
        }
    )

    result = explain_prediction(classification_model, data, "classification")

    assert len(result["feature_effects"]) > 0
    assert len(result["feature_effects"]) <= 5
    assert "feature" in result["feature_effects"][0]
    assert "prediction_change" in result["feature_effects"][0]


def test_regression_prediction_explanation(regression_model):
    data = pd.DataFrame(
        {
            "area": [1.5],
            "bedrooms": [0.3],
            "age": [1.0],
        }
    )

    result = explain_prediction(regression_model, data, "regression")

    assert result["task_type"] == "regression"
    assert isinstance(result["prediction"], (int, float, np.number))
    assert "summary" in result
    assert "predicted numerical value" in result["summary"]


def test_regression_feature_effects(regression_model):
    data = pd.DataFrame(
        {
            "area": [1.5],
            "bedrooms": [0.3],
            "age": [1.0],
        }
    )

    result = explain_prediction(regression_model, data, "regression")

    assert len(result["feature_effects"]) > 0
    assert "prediction_change" in result["feature_effects"][0]


def test_top_n_limits_feature_effects(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "score": [0.5],
        }
    )

    result = explain_prediction(
        classification_model,
        data,
        "classification",
        top_n=2,
    )

    assert len(result["feature_effects"]) <= 2


def test_invalid_model():
    data = pd.DataFrame({"age": [35]})

    with pytest.raises(TypeError, match="sklearn Pipeline"):
        explain_prediction(
            None,  # type: ignore[arg-type]
            data,
            "classification",
        )


def test_invalid_input_type(classification_model):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        explain_prediction(
            classification_model,
            [35, 50000, 650],  # type: ignore[arg-type]
            "classification",
        )


def test_empty_input(classification_model):
    data = pd.DataFrame(columns=["age", "income", "score"])

    with pytest.raises(ValueError, match="exactly one record"):
        explain_prediction(classification_model, data, "classification")


def test_multiple_records(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2, 0.4],
            "income": [-0.3, 0.6],
            "score": [0.5, 0.7],
        }
    )

    with pytest.raises(ValueError, match="exactly one record"):
        explain_prediction(classification_model, data, "classification")


def test_invalid_task_type(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "score": [0.5],
        }
    )

    with pytest.raises(ValueError, match="Unsupported task type"):
        explain_prediction(classification_model, data, "clustering")


def test_invalid_top_n(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "score": [0.5],
        }
    )

    with pytest.raises(ValueError, match="positive integer"):
        explain_prediction(
            classification_model,
            data,
            "classification",
            top_n=0,
        )


def test_mismatched_columns(classification_model):
    data = pd.DataFrame(
        {
            "age": [0.2],
            "income": [-0.3],
            "salary": [0.5],
        }
    )

    with pytest.raises(ValueError, match="do not match"):
        explain_prediction(classification_model, data, "classification")


def test_unfitted_pipeline():
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )

    data = pd.DataFrame({"age": [35]})

    with pytest.raises(Exception):
        explain_prediction(model, data, "classification")
