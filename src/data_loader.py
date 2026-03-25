# src/data_loader.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DATASET_FILENAME = "Mall Customers Dataset.csv"


COLUMN_ALIASES: dict[str, list[str]] = {
    "customer_id": [
        "CustomerID",
        "Customer ID",
        "customer_id",
        "customerid",
    ],
    "gender": [
        "Gender",
        "gender",
    ],
    "age": [
        "Age",
        "age",
    ],
    "annual_income": [
        "Annual Income (k$)",
        "Annual Income",
        "AnnualIncome",
        "annual_income",
        "annual income",
    ],
    "spending_score": [
        "Spending Score (1-100)",
        "Spending Score",
        "SpendingScore",
        "spending_score",
        "spending score",
    ],
}


@dataclass(frozen=True)
class DatasetInspection:
    """Immutable summary of the raw dataset state."""

    row_count: int
    column_count: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    duplicate_row_count: int
    head_preview: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing_values": self.missing_values,
            "duplicate_row_count": self.duplicate_row_count,
            "head_preview": self.head_preview,
        }


def get_project_root() -> Path:
    """
    Return the project root directory.

    This file lives inside:
        <project_root>/src/data_loader.py

    So the project root is the parent of the current file's directory.
    """
    return Path(__file__).resolve().parent.parent


def get_raw_data_dir() -> Path:
    """Return the raw data directory path."""
    return get_project_root() / "data" / "raw"


def get_dataset_path(filename: str = DEFAULT_DATASET_FILENAME) -> Path:
    """Return the full path to the raw dataset file."""
    return get_raw_data_dir() / filename


def load_customer_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """
    Load the customer dataset from CSV.

    Parameters
    ----------
    csv_path:
        Optional explicit path to the CSV file.
        If omitted, the default raw dataset path is used.

    Returns
    -------
    pd.DataFrame
        The raw customer dataset exactly as read from disk.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If the CSV loads but contains no rows.
    """
    path = Path(csv_path) if csv_path is not None else get_dataset_path()

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file was not found: {path}\n"
            f"Expected the CSV inside: {get_raw_data_dir()}"
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(f"Dataset is empty: {path}")

    return dataframe


def inspect_dataset(dataframe: pd.DataFrame, preview_rows: int = 5) -> DatasetInspection:
    """
    Build a structured inspection summary for the dataset.

    This function does not modify the dataset.
    It only reports what is currently inside it.
    """
    return DatasetInspection(
        row_count=int(dataframe.shape[0]),
        column_count=int(dataframe.shape[1]),
        columns=[str(column) for column in dataframe.columns.tolist()],
        dtypes={str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        missing_values={
            str(column): int(count)
            for column, count in dataframe.isnull().sum().to_dict().items()
        },
        duplicate_row_count=int(dataframe.duplicated().sum()),
        head_preview=dataframe.head(preview_rows).to_dict(orient="records"),
    )


def _normalize_column_name(column_name: str) -> str:
    """
    Normalize a column name for matching.

    Example:
        'Annual Income (k$)' -> 'annualincomek'
    """
    cleaned = "".join(character for character in column_name.lower() if character.isalnum())
    return cleaned


def resolve_column_mapping(
    dataframe: pd.DataFrame,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """
    Resolve important business columns from the raw dataset headers.

    Returns a mapping like:
        {
            "customer_id": "CustomerID",
            "gender": "Gender",
            "age": "Age",
            "annual_income": "Annual Income (k$)",
            "spending_score": "Spending Score (1-100)",
        }

    Raises
    ------
    ValueError
        If one or more required columns cannot be found.
    """
    alias_map = aliases or COLUMN_ALIASES
    normalized_actual_columns = {
        _normalize_column_name(str(column)): str(column)
        for column in dataframe.columns
    }

    resolved: dict[str, str] = {}
    missing_keys: list[str] = []

    for canonical_name, candidate_names in alias_map.items():
        matched_column: str | None = None

        for candidate in candidate_names:
            normalized_candidate = _normalize_column_name(candidate)
            if normalized_candidate in normalized_actual_columns:
                matched_column = normalized_actual_columns[normalized_candidate]
                break

        if matched_column is None:
            missing_keys.append(canonical_name)
        else:
            resolved[canonical_name] = matched_column

    if missing_keys:
        available_columns = ", ".join(str(column) for column in dataframe.columns.tolist())
        missing_text = ", ".join(missing_keys)
        raise ValueError(
            "Required dataset columns could not be resolved.\n"
            f"Missing logical columns: {missing_text}\n"
            f"Available raw columns: {available_columns}"
        )

    return resolved


def format_inspection_report(inspection: DatasetInspection) -> str:
    """
    Convert a DatasetInspection object into a readable plain-text report.

    This makes debugging easier before any preprocessing starts.
    """
    lines: list[str] = [
        "DATASET INSPECTION REPORT",
        "-" * 80,
        f"Rows: {inspection.row_count}",
        f"Columns: {inspection.column_count}",
        "",
        "Column Names:",
    ]

    for column in inspection.columns:
        lines.append(f"  - {column}")

    lines.extend(
        [
            "",
            "Data Types:",
        ]
    )
    for column, dtype in inspection.dtypes.items():
        lines.append(f"  - {column}: {dtype}")

    lines.extend(
        [
            "",
            "Missing Values:",
        ]
    )
    for column, missing_count in inspection.missing_values.items():
        lines.append(f"  - {column}: {missing_count}")

    lines.extend(
        [
            "",
            f"Duplicate Rows: {inspection.duplicate_row_count}",
            "",
            "Preview Rows:",
        ]
    )

    for index, row in enumerate(inspection.head_preview, start=1):
        lines.append(f"  Row {index}: {row}")

    return "\n".join(lines)


if __name__ == "__main__":
    dataset = load_customer_dataset()
    inspection = inspect_dataset(dataset)
    column_mapping = resolve_column_mapping(dataset)

    print(format_inspection_report(inspection))
    print("\nRESOLVED COLUMN MAPPING")
    print("-" * 80)
    for logical_name, raw_name in column_mapping.items():
        print(f"{logical_name}: {raw_name}")