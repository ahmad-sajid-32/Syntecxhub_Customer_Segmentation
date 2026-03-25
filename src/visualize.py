# src/visualize.py

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_loader import load_customer_dataset
from preprocess import PreparedDataset, prepare_customer_segmentation_data
from train_kmeans import (
    DEFAULT_CLUSTER_LABEL_COLUMN,
    DEFAULT_MAX_K,
    DEFAULT_MIN_K,
    ElbowAnalysis,
    KMeansTrainingResult,
    run_elbow_analysis,
    train_final_kmeans_model,
)


DEFAULT_ELBOW_PLOT_FILENAME = "elbow_method.png"
DEFAULT_CLUSTER_PLOT_FILENAME = "customer_clusters.png"


def get_project_root() -> Path:
    """
    Return the project root directory.
    """
    return Path(__file__).resolve().parent.parent


def get_plot_output_dir() -> Path:
    """
    Return the plots output directory.
    """
    return get_project_root() / "outputs" / "plots"


def ensure_directory_exists(directory_path: Path) -> None:
    """
    Create the directory if it does not already exist.
    """
    directory_path.mkdir(parents=True, exist_ok=True)


def save_elbow_plot(
    elbow_analysis: ElbowAnalysis,
    output_filename: str = DEFAULT_ELBOW_PLOT_FILENAME,
) -> Path:
    """
    Save the elbow method plot to the plots output directory.
    """
    output_directory = get_plot_output_dir()
    ensure_directory_exists(output_directory)

    output_path = output_directory / output_filename
    elbow_dataframe = elbow_analysis.to_dataframe()

    plt.figure(figsize=(8, 5))
    plt.plot(
        elbow_dataframe["k"],
        elbow_dataframe["inertia"],
        marker="o",
        linewidth=2,
    )
    plt.xticks(elbow_dataframe["k"].tolist())
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Customer Segmentation")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def build_cluster_plot_dataframe(
    prepared_dataset: PreparedDataset,
    training_result: KMeansTrainingResult,
) -> pd.DataFrame:
    """
    Build the dataframe used for the customer cluster plot.

    This uses the original feature scale so the chart stays human-readable.
    """
    cluster_plot_dataframe = prepared_dataset.feature_dataframe.copy(deep=True)
    cluster_plot_dataframe[DEFAULT_CLUSTER_LABEL_COLUMN] = training_result.labels.to_numpy()
    return cluster_plot_dataframe


def save_cluster_plot(
    prepared_dataset: PreparedDataset,
    training_result: KMeansTrainingResult,
    output_filename: str = DEFAULT_CLUSTER_PLOT_FILENAME,
) -> Path:
    """
    Save the customer cluster plot using annual income vs spending score.

    Why this view:
    - it is the most common and business-readable 2D view for this dataset,
    - it makes segment separation easier to interpret,
    - age is still part of the clustering model even if it is not on the chart axes.
    """
    output_directory = get_plot_output_dir()
    ensure_directory_exists(output_directory)

    output_path = output_directory / output_filename
    cluster_plot_dataframe = build_cluster_plot_dataframe(prepared_dataset, training_result)

    centroids_dataframe = pd.DataFrame(training_result.summary.original_scale_centroids)

    x_column = "annual_income"
    y_column = "spending_score"

    x_axis_label = prepared_dataset.summary.selected_raw_columns["annual_income"]
    y_axis_label = prepared_dataset.summary.selected_raw_columns["spending_score"]

    plt.figure(figsize=(9, 6))
    cluster_ids = sorted(cluster_plot_dataframe[DEFAULT_CLUSTER_LABEL_COLUMN].unique().tolist())
    colormap = plt.get_cmap("tab10")

    for color_index, cluster_id in enumerate(cluster_ids):
        cluster_subset = cluster_plot_dataframe[
            cluster_plot_dataframe[DEFAULT_CLUSTER_LABEL_COLUMN] == cluster_id
        ]

        plt.scatter(
            cluster_subset[x_column],
            cluster_subset[y_column],
            s=60,
            alpha=0.8,
            label=f"Cluster {cluster_id}",
            color=colormap(color_index % 10),
        )

    plt.scatter(
        centroids_dataframe[x_column],
        centroids_dataframe[y_column],
        s=260,
        marker="X",
        color="black",
        label="Centroids",
    )

    for cluster_id, centroid_row in centroids_dataframe.iterrows():
        plt.annotate(
            text=f"C{cluster_id}",
            xy=(centroid_row[x_column], centroid_row[y_column]),
            xytext=(6, 6),
            textcoords="offset points",
        )

    plt.xlabel(x_axis_label)
    plt.ylabel(y_axis_label)
    plt.title(
        f"Customer Segments (k={training_result.summary.n_clusters})\n"
        "Axes shown on original business scale"
    )
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def format_visualization_report(
    elbow_plot_path: Path,
    cluster_plot_path: Path | None,
) -> str:
    """
    Build a readable plain-text report for generated plots.
    """
    lines: list[str] = [
        "VISUALIZATION REPORT",
        "-" * 80,
        f"Elbow Plot Saved: {elbow_plot_path}",
    ]

    if cluster_plot_path is None:
        lines.append("Cluster Plot Saved: not generated")
        lines.append("Reason: no final k value was provided.")
    else:
        lines.append(f"Cluster Plot Saved: {cluster_plot_path}")

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Build the command-line interface for visualization generation.
    """
    parser = argparse.ArgumentParser(
        description="Generate elbow and optional customer cluster plots."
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
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Final cluster count. If omitted, only the elbow plot is created.",
    )
    return parser


if __name__ == "__main__":
    parser = build_argument_parser()
    arguments = parser.parse_args()

    raw_dataset = load_customer_dataset()
    prepared_dataset = prepare_customer_segmentation_data(raw_dataset)

    elbow_analysis = run_elbow_analysis(
        scaled_feature_dataframe=prepared_dataset.scaled_feature_dataframe,
        min_k=arguments.min_k,
        max_k=arguments.max_k,
    )
    elbow_plot_path = save_elbow_plot(elbow_analysis)

    cluster_plot_path: Path | None = None
    if arguments.k is not None:
        training_result = train_final_kmeans_model(
            prepared_dataset=prepared_dataset,
            n_clusters=arguments.k,
        )
        cluster_plot_path = save_cluster_plot(
            prepared_dataset=prepared_dataset,
            training_result=training_result,
        )

    print(format_visualization_report(elbow_plot_path, cluster_plot_path))