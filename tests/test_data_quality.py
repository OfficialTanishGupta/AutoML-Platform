import pandas as pd
import pytest

from src.data.quality import assess_data_quality


def test_assess_data_quality_returns_dataset_dimensions():
    df = pd.DataFrame(
        {
            "age": [20, 25, 30],
            "salary": [30000, 40000, 50000],
        }
    )

    result = assess_data_quality(df)

    assert result["total_rows"] == 3
    assert result["total_columns"] == 2


def test_detects_missing_values():
    df = pd.DataFrame(
        {
            "age": [20, None, 30],
            "salary": [30000, 40000, None],
        }
    )

    result = assess_data_quality(df)

    assert result["missing_cells"] == 2
    assert result["missing_percentage"] == pytest.approx(33.33, abs=0.01)


def test_detects_duplicate_rows():
    df = pd.DataFrame(
        {
            "age": [20, 25, 20],
            "salary": [30000, 40000, 30000],
        }
    )

    result = assess_data_quality(df)

    assert result["duplicate_rows"] == 1


def test_detects_constant_columns():
    df = pd.DataFrame(
        {
            "age": [20, 25, 30],
            "country": ["India", "India", "India"],
        }
    )

    result = assess_data_quality(df)

    assert "country" in result["constant_columns"]


def test_detects_high_missing_columns():
    df = pd.DataFrame(
        {
            "age": [20, None, None, 30],
            "salary": [30000, 40000, 50000, 60000],
        }
    )

    result = assess_data_quality(df, missing_threshold=0.5)

    assert "age" in result["high_missing_columns"]


def test_returns_no_issues_for_clean_dataset():
    df = pd.DataFrame(
        {
            "age": [20, 25, 30],
            "salary": [30000, 40000, 50000],
        }
    )

    result = assess_data_quality(df)

    assert result["issues"] == []


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError):
        assess_data_quality(pd.DataFrame())


def test_rejects_invalid_missing_threshold():
    df = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(ValueError):
        assess_data_quality(df, missing_threshold=1.5)
