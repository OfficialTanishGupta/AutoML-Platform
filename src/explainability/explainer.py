import pandas as pd


from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import Bunch


def explain_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test,
    task_type: str,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Calculate permutation feature importance for a trained model."""

    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a sklearn Pipeline.")

    check_is_fitted(model)

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_test.empty:
        raise ValueError("X_test cannot be empty.")

    if X_test.columns.duplicated().any():
        raise ValueError("X_test contains duplicate column names.")

    if any(str(column).strip() == "" for column in X_test.columns):
        raise ValueError("X_test contains empty column names.")

    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have matching row counts.")

    if pd.isna(y_test).any():
        raise ValueError("y_test contains missing values.")

    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type.")

    if not isinstance(n_repeats, int) or isinstance(n_repeats, bool) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")

    scoring = (
        "f1_weighted"
        if task_type == "classification"
        else "neg_root_mean_squared_error"
    )

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    if isinstance(result, Bunch):
        importance_mean = result.importances_mean
        importance_std = result.importances_std
    else:
        raise ValueError("Multi-metric permutation importance is not supported.")

    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": importance_mean,
            "importance_std": importance_std,
        }
    )

    return importance_df.sort_values(
        by="importance_mean",
        ascending=False,
    ).reset_index(drop=True)
