
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from src.models.trainer import train_model
from src.prediction.predictor import predict_new_data


@pytest.fixture
def classification_model():
    X = pd.DataFrame({
        "Age": [22, 25, 35, 45, 52, 60, 28, 38],
        "Department": [
            "IT", "HR", "IT", "Finance",
            "HR", "Finance", "IT", "HR",
        ],
    })

    y = pd.Series(
        ["No", "No", "Yes", "Yes", "No", "Yes", "No", "Yes"]
    )

    return train_model(X, y, "classification", "random_forest")


@pytest.fixture
def regression_model():
    X = pd.DataFrame({
        "Experience": [1, 2, 3, 4, 5, 6],
        "Department": ["IT", "HR", "IT", "Finance", "HR", "Finance"],
    })

    y = pd.Series([20000, 25000, 35000, 40000, 50000, 60000])

    return train_model(X, y, "regression", "random_forest")


def test_classification_predictions(classification_model):
    new_data = pd.DataFrame({
        "Age": [30, 40],
        "Department": ["IT", "HR"],
    })

    results = predict_new_data(
        classification_model, new_data, "classification"
    )

    assert len(results) == 2
    assert "prediction" in results.columns
    assert "confidence" in results.columns
    assert results["confidence"].between(0, 1).all()


def test_regression_predictions(regression_model):
    new_data = pd.DataFrame({
        "Experience": [2, 5],
        "Department": ["IT", "HR"],
    })

    results = predict_new_data(
        regression_model, new_data, "regression"
    )

    assert len(results) == 2
    assert "prediction" in results.columns
    assert "confidence" not in results.columns


def test_reordered_columns_are_supported(classification_model):
    new_data = pd.DataFrame({
        "Department": ["IT", "HR"],
        "Age": [30, 40],
    })

    results = predict_new_data(
        classification_model, new_data, "classification"
    )

    assert len(results) == 2


def test_missing_columns_raise_error(classification_model):
    new_data = pd.DataFrame({
        "Age": [30, 40],
    })

    with pytest.raises(ValueError, match="Missing"):
        predict_new_data(
            classification_model, new_data, "classification"
        )


def test_extra_columns_raise_error(classification_model):
    new_data = pd.DataFrame({
        "Age": [30, 40],
        "Department": ["IT", "HR"],
        "Salary": [30000, 40000],
    })

    with pytest.raises(ValueError, match="Extra"):
        predict_new_data(
            classification_model, new_data, "classification"
        )


def test_empty_input_raises_error(classification_model):
    new_data = pd.DataFrame(columns=["Age", "Department"])

    with pytest.raises(ValueError, match="empty"):
        predict_new_data(
            classification_model, new_data, "classification"
        )


def test_invalid_task_type_raises_error(classification_model):
    new_data = pd.DataFrame({
        "Age": [30],
        "Department": ["IT"],
    })

    with pytest.raises(ValueError, match="Unsupported task type"):
        predict_new_data(
            classification_model, new_data, "clustering"
        )
