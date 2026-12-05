import numpy as np
import pandas as pd
import pytest


from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explainability.explainer import explain_model


@pytest.fixture
def classification_data():
    X = pd.DataFrame(
        {
            "feature_1": np.arange(100, dtype=float),
            "feature_2": np.random.default_rng(42).normal(size=100),
        }
    )
    y = pd.Series((X["feature_1"] > 50).astype(int))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X, y)

    return model, X, y


@pytest.fixture
def regression_data():
    X = pd.DataFrame(
        {
            "feature_1": np.arange(100, dtype=float),
            "feature_2": np.random.default_rng(42).normal(size=100),
        }
    )
    y = pd.Series(2 * X["feature_1"] - 3 * X["feature_2"])

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", LinearRegression()),
        ]
    )
    model.fit(X, y)

    return model, X, y


def test_classification_feature_importance(classification_data):
    model, X, y = classification_data

    result = explain_model(model, X, y, task_type="classification", n_repeats=2)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == [
        "feature",
        "importance_mean",
        "importance_std",
    ]
    assert len(result) == 2
    assert set(result["feature"]) == set(X.columns)


def test_regression_feature_importance(regression_data):
    model, X, y = regression_data

    result = explain_model(model, X, y, task_type="regression", n_repeats=2)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert result["importance_mean"].notna().all()


def test_invalid_model():
    with pytest.raises(TypeError, match="Model must be a sklearn Pipeline"):
        explain_model(
            "invalid",  # type: ignore[arg-type]
            pd.DataFrame({"feature": [1, 2]}),
            pd.Series([0, 1]),
            "classification",
        )


def test_empty_test_dataset(classification_data):
    model, _, _ = classification_data

    with pytest.raises(ValueError, match="X_test cannot be empty"):
        explain_model(
            model,
            pd.DataFrame(columns=["feature_1", "feature_2"]),
            pd.Series(dtype=int),
            "classification",
        )


def test_invalid_task_type(classification_data):
    model, X, y = classification_data

    with pytest.raises(ValueError, match="Unsupported task type"):
        explain_model(model, X, y, task_type="clustering")


def test_mismatched_row_counts(classification_data):
    model, X, y = classification_data

    with pytest.raises(ValueError, match="matching row counts"):
        explain_model(model, X, y.iloc[:-1], "classification")


def test_missing_target_values(classification_data):
    model, X, y = classification_data
    y = y.copy()
    y.iloc[0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        explain_model(model, X, y, "classification")


def test_invalid_n_repeats(classification_data):
    model, X, y = classification_data

    with pytest.raises(ValueError, match="positive integer"):
        explain_model(model, X, y, "classification", n_repeats=0)
