from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def save_model(
    model: Pipeline,
    filepath: str | Path,
) -> Path:
    """Save a trained ML pipeline to disk."""

    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a sklearn Pipeline.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model must be trained before saving.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    return path


def load_model(filepath: str | Path) -> Pipeline:
    """Load a saved ML pipeline from disk."""

    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Model path is not a file: {path}")

    model = joblib.load(path)

    if not isinstance(model, Pipeline):
        raise TypeError("Saved object is not a sklearn Pipeline.")

    return model
