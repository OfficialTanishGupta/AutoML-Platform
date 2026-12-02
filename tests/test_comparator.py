import pandas as pd
import pytest

from src.evaluation.comparator import compare_models


@pytest.fixture
def classification_data():
    X_train = pd.DataFrame(
        {
            "age": [22, 25, 30, 35, 40, 45, 50, 55],
            "salary": [25000, 30000, 40000, 50000, 60000, 70000, 80000, 90000],
        }
    )
    y_train = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    X_test = pd.DataFrame(
        {
            "age": [28, 48, 32, 52],
            "salary": [35000, 75000, 45000, 85000],
        }
    )
    y_test = pd.Series([0, 1, 0, 1])

    return X_train, y_train, X_test, y_test


@pytest.fixture
def regression_data():
    X_train = pd.DataFrame(
        {
            "size": [500, 600, 700, 800, 900, 1000, 1100, 1200],
            "bedrooms": [1, 1, 2, 2, 3, 3, 4, 4],
        }
    )
    y_train = pd.Series([100, 120, 140, 160, 180, 200, 220, 240])

    X_test = pd.DataFrame(
        {
            "size": [650, 950, 1050],
            "bedrooms": [2, 3, 4],
        }
    )
    y_test = pd.Series([130, 190, 210])

    return X_train, y_train, X_test, y_test


def test_compare_classification_models(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    result = compare_models(X_train, y_train, X_test, y_test, "classification")

    assert len(result) == 2
    assert result["rank"].tolist() == [1, 2]
    assert "f1_score" in result.columns
    assert "accuracy" in result.columns


def test_compare_regression_models(regression_data):
    X_train, y_train, X_test, y_test = regression_data

    result = compare_models(X_train, y_train, X_test, y_test, "regression")

    assert len(result) == 2
    assert result["rank"].tolist() == [1, 2]
    assert "rmse" in result.columns
    assert "mae" in result.columns


def test_custom_model_selection(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    result = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        "classification",
        model_names=["logistic_regression"],
    )

    assert len(result) == 1
    assert result.iloc[0]["model"] == "logistic_regression"


def test_unsupported_task_type_raises_error(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    with pytest.raises(ValueError, match="Unsupported task type"):
        compare_models(X_train, y_train, X_test, y_test, "clustering")


def test_empty_model_list_raises_error(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    with pytest.raises(ValueError, match="At least one model"):
        compare_models(
            X_train, y_train, X_test, y_test, "classification", model_names=[]
        )


def test_duplicate_models_raise_error(classification_data):
    X_train, y_train, X_test, y_test = classification_data

    with pytest.raises(ValueError, match="Duplicate model"):
        compare_models(
            X_train,
            y_train,
            X_test,
            y_test,
            "classification",
            model_names=["logistic_regression", "logistic_regression"],
        )
