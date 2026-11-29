import pandas as pd
import pytest

from src.models.trainer import train_model
from src.evaluation.evaluator import evaluate_model


@pytest.fixture
def classification_data():
    X_train = pd.DataFrame(
        {
            "Age": [22, 25, 35, 45, 52, 60, 28, 38],
            "Department": [
                "IT",
                "HR",
                "IT",
                "Finance",
                "HR",
                "Finance",
                "IT",
                "HR",
            ],
        }
    )

    y_train = pd.Series(["No", "No", "Yes", "Yes", "No", "Yes", "No", "Yes"])

    X_test = pd.DataFrame(
        {
            "Age": [24, 50, 32, 55],
            "Department": ["IT", "HR", "Finance", "IT"],
        }
    )

    y_test = pd.Series(["No", "No", "Yes", "Yes"])

    return X_train, y_train, X_test, y_test


@pytest.fixture
def regression_data():
    X_train = pd.DataFrame(
        {
            "Experience": [1, 2, 3, 4, 5, 6],
            "Department": ["IT", "HR", "IT", "Finance", "HR", "Finance"],
        }
    )

    y_train = pd.Series([20000, 25000, 35000, 40000, 50000, 60000])

    X_test = pd.DataFrame(
        {
            "Experience": [2, 4, 5],
            "Department": ["IT", "Finance", "HR"],
        }
    )

    y_test = pd.Series([25000, 40000, 50000])

    return X_train, y_train, X_test, y_test


def test_classification_evaluation(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    model = train_model(X_train, y_train, "classification", "random_forest")

    metrics = evaluate_model(model, X_test, y_test, "classification")

    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score"}

    assert all(0 <= value <= 1 for value in metrics.values())


def test_regression_evaluation(regression_data):
    X_train, y_train, X_test, y_test = regression_data

    model = train_model(X_train, y_train, "regression", "random_forest")

    metrics = evaluate_model(model, X_test, y_test, "regression")

    assert set(metrics) == {"mae", "mse", "rmse", "r2"}

    assert metrics["mae"] >= 0
    assert metrics["mse"] >= 0
    assert metrics["rmse"] >= 0


def test_mismatched_row_counts(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    model = train_model(X_train, y_train, "classification")

    with pytest.raises(ValueError, match="equal row counts"):
        evaluate_model(model, X_test.iloc[:-1], y_test, "classification")


def test_empty_test_data(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    model = train_model(X_train, y_train, "classification")

    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_model(model, X_test.iloc[0:0], y_test.iloc[0:0], "classification")


def test_missing_target_values(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    model = train_model(X_train, y_train, "classification")
    y_test.iloc[0] = None

    with pytest.raises(ValueError, match="missing values"):
        evaluate_model(model, X_test, y_test, "classification")


def test_invalid_task_type(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    model = train_model(X_train, y_train, "classification")

    with pytest.raises(ValueError, match="Unsupported task type"):
        evaluate_model(model, X_test, y_test, "clustering")


def test_regression_requires_numeric_target(regression_data):
    X_train, y_train, X_test, _ = regression_data

    model = train_model(X_train, y_train, "regression")

    y_test = pd.Series(["Low", "Medium", "High"])

    with pytest.raises(ValueError, match="numeric values"):
        evaluate_model(model, X_test, y_test, "regression")
