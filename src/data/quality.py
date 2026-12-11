import pandas as pd


def assess_data_quality(
    df: pd.DataFrame,
    missing_threshold: float = 0.5,
) -> dict:
    """Assess dataset quality and identify common data issues."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("DataFrame must not be empty.")

    if not 0 <= missing_threshold <= 1:
        raise ValueError("missing_threshold must be between 0 and 1.")

    total_rows, total_columns = df.shape

    missing_cells = int(df.isna().sum().sum())
    total_cells = total_rows * total_columns

    missing_percentage = (missing_cells / total_cells) * 100 if total_cells > 0 else 0.0

    duplicate_rows = int(df.duplicated().sum())

    constant_columns = [
        column for column in df.columns if df[column].nunique(dropna=False) <= 1
    ]

    missing_ratios = df.isna().mean()

    high_missing_columns = [
        column
        for column, ratio in missing_ratios.items()
        if ratio > 0 and ratio >= missing_threshold
    ]

    issues = []

    if missing_cells > 0:
        issues.append(f"Dataset contains {missing_cells} missing cells.")

    if duplicate_rows > 0:
        issues.append(f"Dataset contains {duplicate_rows} duplicate rows.")

    if constant_columns:
        issues.append(f"Constant columns detected: {constant_columns}.")

    if high_missing_columns:
        issues.append(
            f"Columns exceed the missing-value threshold: " f"{high_missing_columns}."
        )

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "missing_cells": missing_cells,
        "missing_percentage": missing_percentage,
        "duplicate_rows": duplicate_rows,
        "constant_columns": constant_columns,
        "high_missing_columns": high_missing_columns,
        "issues": issues,
    }
