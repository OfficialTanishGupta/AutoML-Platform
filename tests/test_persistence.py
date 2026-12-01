import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.models.persistence import save_model, load_model


@pytest.fixture
def trained_model():
    X = pd.DataFrame(
        {
            "age": [22, 25, 30, 35, 40, 45],
            "salary": [25000, 30000, 40000, 50000, 60000, 70000],
        }
    )

    y = pd.Series([0, 0, 0, 1, 1, 1])

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression()),
        ]
    )

    model.fit(X, y)

    return model, X


def test_save_model(trained_model, tmp_path):
    model, _ = trained_model
    filepath = tmp_path / "model.joblib"

    result = save_model(model, filepath)

    assert result == filepath
    assert filepath.exists()


def test_load_model(trained_model, tmp_path):
    model, _ = trained_model
    filepath = tmp_path / "model.joblib"

    save_model(model, filepath)
    loaded_model = load_model(filepath)

    assert isinstance(loaded_model, Pipeline)


def test_loaded_model_predictions_match(trained_model, tmp_path):
    model, X = trained_model
    filepath = tmp_path / "model.joblib"

    save_model(model, filepath)
    loaded_model = load_model(filepath)

    original_predictions = model.predict(X)
    loaded_predictions = loaded_model.predict(X)

    assert (original_predictions == loaded_predictions).all()


def test_save_model_creates_parent_directories(trained_model, tmp_path):
    model, _ = trained_model
    filepath = tmp_path / "nested" / "models" / "model.joblib"

    save_model(model, filepath)

    assert filepath.exists()


def test_load_missing_model_raises_error(tmp_path):
    filepath = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(filepath)


def test_save_untrained_model_raises_error():
    model = Pipeline(
        [
            ("classifier", LogisticRegression()),
        ]
    )

    with pytest.raises(ValueError, match="trained"):
        save_model(model, "model.joblib")


def test_save_invalid_object_raises_error():
    with pytest.raises(TypeError):
        save_model("not a model", "model.joblib")  # type: ignore[arg-type]


def test_load_invalid_object_raises_error(tmp_path):
    filepath = tmp_path / "invalid.joblib"

    import joblib

    joblib.dump({"not": "a pipeline"}, filepath)

    with pytest.raises(TypeError, match="Pipeline"):
        load_model(filepath)
