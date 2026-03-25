# src/preprocess.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_loader import load_customer_dataset, resolve_column_mapping


DEFAULT_CLUSTER_FEATURE_KEYS: tuple[str, ...] = (
    "age",
    "annual_income",
    "spending_score",
)


EXCLUDED_COLUMN_REASONS: dict[str, str] = {
    "CustomerID": "Identifier only. IDs are labels, not customer behavior.",
    "Gender": "Excluded in this baseline model to keep the clustering purely numeric and task-focused.",
    "Satisfaction": "Undocumented extra field in this dataset variant. Do not assume it belongs in the baseline model.",
    "NOV": "Undocumented extra field in this dataset variant. Do not assume it belongs in the baseline model.",
    "Name": "Personally identifiable text. Not appropriate for distance-based clustering.",
    "Email address": "Personally identifiable text. Not appropriate for distance-based clustering.",
    "Occupation": "Free-text categorical field. Excluded from the baseline K-Means model.",
}


@dataclass(frozen=True)
class PreprocessingSummary:
    """Immutable summary of what preprocessing did."""

    input_row_count: int
    output_row_count: int
    dropped_duplicate_row_count: int
    selected_raw_columns: dict[str, str]
    selected_feature_columns: list[str]
    excluded_columns: dict[str, str]
    missing_values_after_cleaning: dict[str, int]
    feature_minimums: dict[str, float]
    feature_maximums: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""
        return {
            "input_row_count": self.input_row_count,
            "output_row_count": self.output_row_count,
            "dropped_duplicate_row_count": self.dropped_duplicate_row_count,
            "selected_raw_columns": self.selected_raw_columns,
            "selected_feature_columns": self.selected_feature_columns,
            "excluded_columns": self.excluded_columns,
            "missing_values_after_cleaning": self.missing_values_after_cleaning,
            "feature_minimums": self.feature_minimums,
            "feature_maximums": self.feature_maximums,
        }


@dataclass
class PreparedDataset:
    """
    Container for model-ready data.

    cleaned_dataframe:
        The full cleaned dataframe with normalized column names and duplicate removal.

    feature_dataframe:
        The selected unscaled numeric feature dataframe used for clustering.

    scaled_feature_dataframe:
        The selected feature dataframe after standard scaling.

    scaler:
        The fitted StandardScaler used to create the scaled feature dataframe.

    summary:
        A structured summary of the preprocessing step.
    """

    cleaned_dataframe: pd.DataFrame
    feature_dataframe: pd.DataFrame
    scaled_feature_dataframe: pd.DataFrame
    scaler: StandardScaler
    summary: PreprocessingSummary


def strip_column_whitespace(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Remove leading and trailing whitespace from column names.

    Example:
        'Satisfaction ' -> 'Satisfaction'
    """
    cleaned_dataframe = dataframe.copy(deep=True)
    cleaned_dataframe.columns = [str(column).strip() for column in cleaned_dataframe.columns]
    return cleaned_dataframe


def drop_exact_duplicate_rows(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Drop exact duplicate rows across the whole dataframe.

    This is intentionally strict.
    It does not remove customers just because they share the same age/income/score.
    """
    input_row_count = int(len(dataframe))
    deduplicated_dataframe = dataframe.drop_duplicates().reset_index(drop=True)
    removed_count = input_row_count - int(len(deduplicated_dataframe))
    return deduplicated_dataframe, removed_count


def resolve_selected_feature_columns(
    dataframe: pd.DataFrame,
    feature_keys: tuple[str, ...] = DEFAULT_CLUSTER_FEATURE_KEYS,
) -> dict[str, str]:
    """
    Resolve the raw dataset columns that will be used as clustering features.

    Returns a mapping like:
        {
            "age": "Age",
            "annual_income": "Annual Income (k$)",
            "spending_score": "Spending Score (1-100)",
        }
    """
    resolved_columns = resolve_column_mapping(dataframe)

    missing_feature_keys = [feature_key for feature_key in feature_keys if feature_key not in resolved_columns]
    if missing_feature_keys:
        missing_text = ", ".join(missing_feature_keys)
        raise ValueError(
            "The dataset does not contain all required baseline clustering features.\n"
            f"Missing logical features: {missing_text}"
        )

    return {feature_key: resolved_columns[feature_key] for feature_key in feature_keys}


def build_feature_dataframe(
    dataframe: pd.DataFrame,
    selected_raw_columns: dict[str, str],
) -> pd.DataFrame:
    """
    Build the unscaled numeric feature dataframe used for clustering.
    """
    raw_feature_columns = [selected_raw_columns["age"], selected_raw_columns["annual_income"], selected_raw_columns["spending_score"]]

    feature_dataframe = dataframe[raw_feature_columns].copy()

    rename_map = {
        selected_raw_columns["age"]: "age",
        selected_raw_columns["annual_income"]: "annual_income",
        selected_raw_columns["spending_score"]: "spending_score",
    }
    feature_dataframe = feature_dataframe.rename(columns=rename_map)

    for column_name in feature_dataframe.columns:
        feature_dataframe[column_name] = pd.to_numeric(feature_dataframe[column_name], errors="coerce")

    missing_counts = {
        str(column): int(count)
        for column, count in feature_dataframe.isnull().sum().to_dict().items()
    }
    columns_with_missing_values = [
        column_name for column_name, missing_count in missing_counts.items() if missing_count > 0
    ]
    if columns_with_missing_values:
        missing_text = ", ".join(columns_with_missing_values)
        raise ValueError(
            "Selected clustering features contain missing or non-numeric values after cleaning.\n"
            f"Problem columns: {missing_text}"
        )

    if feature_dataframe.empty:
        raise ValueError("Feature dataframe is empty after preprocessing.")

    return feature_dataframe


def scale_feature_dataframe(feature_dataframe: pd.DataFrame) -> tuple[StandardScaler, pd.DataFrame]:
    """
    Scale the selected numeric features with StandardScaler.
    """
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(feature_dataframe)

    scaled_feature_dataframe = pd.DataFrame(
        scaled_array,
        columns=feature_dataframe.columns.tolist(),
        index=feature_dataframe.index,
    )

    return scaler, scaled_feature_dataframe


def build_excluded_column_summary(
    dataframe: pd.DataFrame,
    selected_raw_columns: dict[str, str],
) -> dict[str, str]:
    """
    Describe why non-selected columns are excluded from the baseline model.
    """
    selected_column_names = set(selected_raw_columns.values())
    excluded_columns: dict[str, str] = {}

    for column_name in dataframe.columns:
        normalized_column_name = str(column_name).strip()

        if normalized_column_name in selected_column_names:
            continue

        excluded_columns[normalized_column_name] = EXCLUDED_COLUMN_REASONS.get(
            normalized_column_name,
            "Excluded from the baseline model because it is not one of the locked clustering features.",
        )

    return excluded_columns


def prepare_customer_segmentation_data(
    raw_dataframe: pd.DataFrame,
    feature_keys: tuple[str, ...] = DEFAULT_CLUSTER_FEATURE_KEYS,
) -> PreparedDataset:
    """
    Run the full preprocessing pipeline for customer segmentation.

    Steps:
    1. Normalize raw column names.
    2. Drop exact duplicate rows.
    3. Resolve the baseline clustering columns.
    4. Build the numeric feature dataframe.
    5. Scale the feature dataframe.
    6. Return a structured preprocessing result.
    """
    input_row_count = int(len(raw_dataframe))

    cleaned_dataframe = strip_column_whitespace(raw_dataframe)
    cleaned_dataframe, dropped_duplicate_row_count = drop_exact_duplicate_rows(cleaned_dataframe)

    if cleaned_dataframe.empty:
        raise ValueError("The cleaned dataframe is empty. Preprocessing cannot continue.")

    selected_raw_columns = resolve_selected_feature_columns(
        cleaned_dataframe,
        feature_keys=feature_keys,
    )

    feature_dataframe = build_feature_dataframe(
        cleaned_dataframe,
        selected_raw_columns=selected_raw_columns,
    )

    scaler, scaled_feature_dataframe = scale_feature_dataframe(feature_dataframe)

    excluded_columns = build_excluded_column_summary(
        cleaned_dataframe,
        selected_raw_columns=selected_raw_columns,
    )

    summary = PreprocessingSummary(
        input_row_count=input_row_count,
        output_row_count=int(len(cleaned_dataframe)),
        dropped_duplicate_row_count=dropped_duplicate_row_count,
        selected_raw_columns=selected_raw_columns,
        selected_feature_columns=feature_dataframe.columns.tolist(),
        excluded_columns=excluded_columns,
        missing_values_after_cleaning={
            str(column): int(count)
            for column, count in feature_dataframe.isnull().sum().to_dict().items()
        },
        feature_minimums={
            str(column): float(feature_dataframe[column].min())
            for column in feature_dataframe.columns
        },
        feature_maximums={
            str(column): float(feature_dataframe[column].max())
            for column in feature_dataframe.columns
        },
    )

    return PreparedDataset(
        cleaned_dataframe=cleaned_dataframe,
        feature_dataframe=feature_dataframe,
        scaled_feature_dataframe=scaled_feature_dataframe,
        scaler=scaler,
        summary=summary,
    )


def format_preprocessing_report(summary: PreprocessingSummary) -> str:
    """
    Convert the preprocessing summary into a readable plain-text report.
    """
    lines: list[str] = [
        "PREPROCESSING REPORT",
        "-" * 80,
        f"Input Rows: {summary.input_row_count}",
        f"Output Rows: {summary.output_row_count}",
        f"Dropped Exact Duplicate Rows: {summary.dropped_duplicate_row_count}",
        "",
        "Selected Raw Columns:",
    ]

    for logical_name, raw_name in summary.selected_raw_columns.items():
        lines.append(f"  - {logical_name}: {raw_name}")

    lines.extend(
        [
            "",
            "Final Feature Columns:",
        ]
    )
    for column_name in summary.selected_feature_columns:
        lines.append(f"  - {column_name}")

    lines.extend(
        [
            "",
            "Missing Values After Cleaning:",
        ]
    )
    for column_name, missing_count in summary.missing_values_after_cleaning.items():
        lines.append(f"  - {column_name}: {missing_count}")

    lines.extend(
        [
            "",
            "Feature Minimums:",
        ]
    )
    for column_name, minimum_value in summary.feature_minimums.items():
        lines.append(f"  - {column_name}: {minimum_value}")

    lines.extend(
        [
            "",
            "Feature Maximums:",
        ]
    )
    for column_name, maximum_value in summary.feature_maximums.items():
        lines.append(f"  - {column_name}: {maximum_value}")

    lines.extend(
        [
            "",
            "Excluded Columns:",
        ]
    )
    for column_name, reason in summary.excluded_columns.items():
        lines.append(f"  - {column_name}: {reason}")

    return "\n".join(lines)


if __name__ == "__main__":
    raw_dataset = load_customer_dataset()
    prepared_dataset = prepare_customer_segmentation_data(raw_dataset)

    print(format_preprocessing_report(prepared_dataset.summary))

    print("\nUNSCALED FEATURE PREVIEW")
    print("-" * 80)
    print(prepared_dataset.feature_dataframe.head().to_string(index=False))

    print("\nSCALED FEATURE PREVIEW")
    print("-" * 80)
    print(prepared_dataset.scaled_feature_dataframe.head().round(4).to_string(index=False))