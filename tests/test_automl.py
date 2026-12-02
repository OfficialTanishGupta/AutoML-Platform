import pandas as pd
import pytest

from src.workflow.automl import run_automl


@pytest.fixture
def classification_dataset():
    return pd.DataFrame(
        {
            "age": [
                22,
                25,
                28,
                30,
                32,
                35,
                38,
                40,
                42,
                45,
                48,
                50,
                52,
                55,
                58,
                60,
                62,
                65,
                68,
                70,
            ],
            "salary": [
                25000,
                28000,
                32000,
                35000,
                38000,
                42000,
                45000,
                48000,
                52000,
                55000,
                58000,
                62000,
                65000,
                68000,
                72000,
                75000,
                78000,
                82000,
                85000,
                90000,
            ],
            "purchased": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
            ],
        }
    )


@pytest.fixture
def regression_dataset():
    return pd.DataFrame(
        {
            "size": [
                500,
                550,
                600,
                650,
                700,
                750,
                800,
                850,
                900,
                950,
                1000,
                1050,
                1100,
                1150,
                1200,
                1250,
                1300,
                1350,
                1400,
                1450,
            ],
            "bedrooms": [
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                3,
                4,
                4,
                4,
                4,
                4,
                5,
                5,
                5,
            ],
            "price": [
                100,
                110,
                120,
                130,
                140,
                150,
                160,
                170,
                180,
                190,
                200,
                210,
                220,
                230,
                240,
                250,
                260,
                270,
                280,
                290,
            ],
        }
    )


def test_run_classification_workflow(classification_dataset):
    result = run_automl(
        classification_dataset,
        target_column="purchased",
    )

    assert result["task_type"] == "classification"
    assert result["best_model_name"] in [
        "logistic_regression",
        "random_forest",
    ]
    assert len(result["comparison"]) == 2
    assert "accuracy" in result["metrics"]
    assert len(result["predictions"]) == len(result["test_target"])


def test_run_regression_workflow(regression_dataset):
    result = run_automl(
        regression_dataset,
        target_column="price",
    )

    assert result["task_type"] == "regression"
    assert result["best_model_name"] in [
        "linear_regression",
        "random_forest",
    ]
    assert len(result["comparison"]) == 2
    assert "rmse" in result["metrics"]
    assert len(result["predictions"]) == len(result["test_target"])


def test_workflow_saves_model(classification_dataset, tmp_path):
    model_path = tmp_path / "saved" / "model.joblib"

    result = run_automl(
        classification_dataset,
        target_column="purchased",
        model_path=model_path,
    )

    assert model_path.exists()
    assert result["best_model"] is not None


def test_missing_target_column_raises_error(classification_dataset):
    with pytest.raises(ValueError, match="not found"):
        run_automl(classification_dataset, target_column="unknown")


def test_missing_target_values_raise_error(classification_dataset):
    dataset = classification_dataset.copy()
    dataset.loc[0, "purchased"] = None

    with pytest.raises(ValueError, match="missing values"):
        run_automl(dataset, target_column="purchased")


def test_invalid_test_size_raises_error(classification_dataset):
    with pytest.raises(ValueError, match="test_size"):
        run_automl(
            classification_dataset,
            target_column="purchased",
            test_size=1.0,
        )


def test_empty_dataset_raises_error():
    with pytest.raises(ValueError, match="empty"):
        run_automl(
            pd.DataFrame(),
            target_column="target",
        )


def test_invalid_input_type_raises_error():
    with pytest.raises(TypeError, match="DataFrame"):
        run_automl("invalid", target_column="target")  # type: ignore[arg-type]
