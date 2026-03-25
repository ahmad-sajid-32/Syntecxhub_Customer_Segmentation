# src/main.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_loader import inspect_dataset, load_customer_dataset
from preprocess import prepare_customer_segmentation_data
from segment_report import (
    SegmentInsight,
    build_cluster_summary_dataframe,
    build_segment_insights,
    build_segment_report_markdown,
    save_cluster_summary_csv,
    save_segment_report_markdown,
)
from train_kmeans import (
    DEFAULT_CLUSTER_LABEL_COLUMN,
    DEFAULT_MAX_K,
    DEFAULT_MIN_K,
    run_elbow_analysis,
    train_final_kmeans_model,
)
from visualize import save_cluster_plot, save_elbow_plot


DEFAULT_FINAL_K = 5
DEFAULT_PROCESSED_DATASET_FILENAME = "customer_segments.csv"
DEFAULT_SEGMENT_NAME_COLUMN = "segment_name"


@dataclass(frozen=True)
class PipelineArtifacts:
    """Structured summary of the full pipeline execution."""

    selected_k: int
    raw_row_count: int
    raw_column_count: int
    cleaned_row_count: int
    feature_columns: list[str]
    processed_dataset_path: Path
    elbow_plot_path: Path
    cluster_plot_path: Path
    cluster_summary_path: Path
    segment_report_path: Path
    cluster_sizes: dict[int, int]
    segment_names: dict[int, str]


def get_project_root() -> Path:
    """
    Return the project root directory.
    """
    return Path(__file__).resolve().parent.parent


def get_processed_data_dir() -> Path:
    """
    Return the processed data directory.
    """
    return get_project_root() / "data" / "processed"


def ensure_directory_exists(directory_path: Path) -> None:
    """
    Create the directory if it does not already exist.
    """
    directory_path.mkdir(parents=True, exist_ok=True)


def build_segment_name_mapping(segment_insights: list[SegmentInsight]) -> dict[int, str]:
    """
    Convert segment insights into a cluster_id -> segment_name mapping.
    """
    return {
        int(insight.cluster_id): str(insight.segment_name)
        for insight in segment_insights
    }


def build_export_dataframe(
    labeled_dataframe: pd.DataFrame,
    segment_name_mapping: dict[int, str],
    label_column: str = DEFAULT_CLUSTER_LABEL_COLUMN,
    segment_name_column: str = DEFAULT_SEGMENT_NAME_COLUMN,
) -> pd.DataFrame:
    """
    Build the final processed dataset for export.

    This keeps the original cleaned columns and adds:
    - cluster
    - segment_name
    """
    export_dataframe = labeled_dataframe.copy(deep=True)
    export_dataframe[segment_name_column] = export_dataframe[label_column].map(segment_name_mapping)

    if export_dataframe[segment_name_column].isnull().any():
        raise ValueError(
            "One or more rows could not be assigned a segment_name.\n"
            "This means the cluster-to-segment mapping is incomplete."
        )

    return export_dataframe


def save_processed_dataset(
    export_dataframe: pd.DataFrame,
    output_filename: str = DEFAULT_PROCESSED_DATASET_FILENAME,
) -> Path:
    """
    Save the final labeled customer dataset to data/processed/.
    """
    output_directory = get_processed_data_dir()
    ensure_directory_exists(output_directory)

    output_path = output_directory / output_filename
    export_dataframe.to_csv(output_path, index=False)
    return output_path


def run_customer_segmentation_pipeline(
    k: int = DEFAULT_FINAL_K,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
) -> PipelineArtifacts:
    """
    Run the full customer segmentation pipeline end-to-end.
    """
    raw_dataset = load_customer_dataset()
    dataset_inspection = inspect_dataset(raw_dataset)

    prepared_dataset = prepare_customer_segmentation_data(raw_dataset)

    elbow_analysis = run_elbow_analysis(
        scaled_feature_dataframe=prepared_dataset.scaled_feature_dataframe,
        min_k=min_k,
        max_k=max_k,
    )
    elbow_plot_path = save_elbow_plot(elbow_analysis)

    training_result = train_final_kmeans_model(
        prepared_dataset=prepared_dataset,
        n_clusters=k,
    )

    cluster_plot_path = save_cluster_plot(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
    )

    cluster_summary_dataframe = build_cluster_summary_dataframe(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
    )
    cluster_summary_path = save_cluster_summary_csv(cluster_summary_dataframe)

    segment_insights = build_segment_insights(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
        cluster_summary_dataframe=cluster_summary_dataframe,
    )

    segment_report_markdown = build_segment_report_markdown(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
        cluster_summary_dataframe=cluster_summary_dataframe,
        segment_insights=segment_insights,
    )
    segment_report_path = save_segment_report_markdown(segment_report_markdown)

    segment_name_mapping = build_segment_name_mapping(segment_insights)
    export_dataframe = build_export_dataframe(
        labeled_dataframe=training_result.labeled_dataframe,
        segment_name_mapping=segment_name_mapping,
    )
    processed_dataset_path = save_processed_dataset(export_dataframe)

    return PipelineArtifacts(
        selected_k=k,
        raw_row_count=int(dataset_inspection.row_count),
        raw_column_count=int(dataset_inspection.column_count),
        cleaned_row_count=int(len(prepared_dataset.cleaned_dataframe)),
        feature_columns=prepared_dataset.feature_dataframe.columns.tolist(),
        processed_dataset_path=processed_dataset_path,
        elbow_plot_path=elbow_plot_path,
        cluster_plot_path=cluster_plot_path,
        cluster_summary_path=cluster_summary_path,
        segment_report_path=segment_report_path,
        cluster_sizes=training_result.summary.cluster_sizes,
        segment_names=segment_name_mapping,
    )


def format_pipeline_report(artifacts: PipelineArtifacts) -> str:
    """
    Build a readable console report for the full pipeline run.
    """
    lines: list[str] = [
        "CUSTOMER SEGMENTATION PIPELINE REPORT",
        "-" * 80,
        f"Selected k: {artifacts.selected_k}",
        f"Raw Dataset Shape: {artifacts.raw_row_count} rows x {artifacts.raw_column_count} columns",
        f"Cleaned Dataset Rows: {artifacts.cleaned_row_count}",
        f"Feature Columns Used: {', '.join(artifacts.feature_columns)}",
        "",
        "Generated Files:",
        f"  - Processed Dataset: {artifacts.processed_dataset_path}",
        f"  - Elbow Plot: {artifacts.elbow_plot_path}",
        f"  - Cluster Plot: {artifacts.cluster_plot_path}",
        f"  - Cluster Summary CSV: {artifacts.cluster_summary_path}",
        f"  - Segment Report Markdown: {artifacts.segment_report_path}",
        "",
        "Cluster Sizes:",
    ]

    for cluster_id, cluster_size in sorted(artifacts.cluster_sizes.items()):
        lines.append(f"  - Cluster {cluster_id}: {cluster_size}")

    lines.extend(
        [
            "",
            "Segment Names:",
        ]
    )

    for cluster_id, segment_name in sorted(artifacts.segment_names.items()):
        lines.append(f"  - Cluster {cluster_id}: {segment_name}")

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Build the command-line interface for the full pipeline.
    """
    parser = argparse.ArgumentParser(
        description="Run the full customer segmentation pipeline."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_FINAL_K,
        help="Final cluster count for K-Means. Default is 5.",
    )
    parser.add_argument(
        "--min-k",
        type=int,
        default=DEFAULT_MIN_K,
        help="Minimum k value for elbow analysis.",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=DEFAULT_MAX_K,
        help="Maximum k value for elbow analysis.",
    )
    return parser


if __name__ == "__main__":
    parser = build_argument_parser()
    arguments = parser.parse_args()

    pipeline_artifacts = run_customer_segmentation_pipeline(
        k=arguments.k,
        min_k=arguments.min_k,
        max_k=arguments.max_k,
    )

    print(format_pipeline_report(pipeline_artifacts))