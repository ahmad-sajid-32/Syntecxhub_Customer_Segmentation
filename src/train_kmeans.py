# src/train_kmeans.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.cluster import KMeans

from data_loader import load_customer_dataset
from preprocess import PreparedDataset, prepare_customer_segmentation_data


DEFAULT_RANDOM_STATE = 42
DEFAULT_MIN_K = 1
DEFAULT_MAX_K = 10
DEFAULT_CLUSTER_LABEL_COLUMN = "cluster"


@dataclass(frozen=True)
class ElbowPoint:
    """Single elbow-method result row."""

    k: int
    inertia: float


@dataclass(frozen=True)
class ElbowAnalysis:
    """Structured elbow-method output."""

    points: list[ElbowPoint]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert elbow results to a dataframe."""
        return pd.DataFrame(
            [
                {
                    "k": point.k,
                    "inertia": point.inertia,
                }
                for point in self.points
            ]
        )


@dataclass(frozen=True)
class KMeansTrainingSummary:
    """Structured summary of a final K-Means training run."""

    n_clusters: int
    random_state: int
    inertia: float
    iteration_count: int
    cluster_sizes: dict[int, int]
    scaled_centroids: list[dict[str, float]]
    original_scale_centroids: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""
        return {
            "n_clusters": self.n_clusters,
            "random_state": self.random_state,
            "inertia": self.inertia,
            "iteration_count": self.iteration_count,
            "cluster_sizes": self.cluster_sizes,
            "scaled_centroids": self.scaled_centroids,
            "original_scale_centroids": self.original_scale_centroids,
        }


@dataclass
class KMeansTrainingResult:
    """
    Full result of a final K-Means training run.

    model:
        The fitted scikit-learn KMeans instance.

    labels:
        The cluster label for each row.

    labeled_dataframe:
        The cleaned dataframe with the cluster label column attached.

    summary:
        A structured summary of the training run.
    """

    model: KMeans
    labels: pd.Series
    labeled_dataframe: pd.DataFrame
    summary: KMeansTrainingSummary


def validate_k_range(min_k: int, max_k: int, sample_count: int) -> None:
    """
    Validate the elbow-method search range.
    """
    if min_k < 1:
        raise ValueError("min_k must be at least 1.")

    if max_k < min_k:
        raise ValueError("max_k must be greater than or equal to min_k.")

    if max_k >= sample_count:
        raise ValueError(
            "max_k must be smaller than the number of samples.\n"
            f"Received max_k={max_k}, sample_count={sample_count}"
        )


def validate_final_cluster_count(n_clusters: int, sample_count: int) -> None:
    """
    Validate the final cluster count for training.

    Final segmentation must have at least 2 clusters.
    """
    if n_clusters < 2:
        raise ValueError("Final n_clusters must be at least 2.")

    if n_clusters >= sample_count:
        raise ValueError(
            "Final n_clusters must be smaller than the number of samples.\n"
            f"Received n_clusters={n_clusters}, sample_count={sample_count}"
        )


def build_kmeans_model(n_clusters: int, random_state: int = DEFAULT_RANDOM_STATE) -> KMeans:
    """
    Create a configured KMeans model.

    Notes:
    - init='k-means++' is the standard smart centroid initialization.
    - n_init='auto' matches the current stable scikit-learn API.
    - random_state is fixed for reproducibility.
    """
    return KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init="auto",
        random_state=random_state,
        algorithm="lloyd",
    )


def run_elbow_analysis(
    scaled_feature_dataframe: pd.DataFrame,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ElbowAnalysis:
    """
    Fit K-Means across a range of k values and collect inertia.

    The elbow method looks for the point where inertia stops dropping sharply.
    """
    sample_count = int(len(scaled_feature_dataframe))
    validate_k_range(min_k=min_k, max_k=max_k, sample_count=sample_count)

    points: list[ElbowPoint] = []

    for k in range(min_k, max_k + 1):
        model = build_kmeans_model(n_clusters=k, random_state=random_state)
        model.fit(scaled_feature_dataframe)
        points.append(
            ElbowPoint(
                k=k,
                inertia=float(model.inertia_),
            )
        )

    return ElbowAnalysis(points=points)


def attach_cluster_labels(
    cleaned_dataframe: pd.DataFrame,
    labels: pd.Series,
    label_column: str = DEFAULT_CLUSTER_LABEL_COLUMN,
) -> pd.DataFrame:
    """
    Attach cluster labels to the cleaned dataframe.
    """
    if len(cleaned_dataframe) != len(labels):
        raise ValueError(
            "Label count does not match dataframe row count.\n"
            f"Dataframe rows: {len(cleaned_dataframe)}\n"
            f"Labels: {len(labels)}"
        )

    labeled_dataframe = cleaned_dataframe.copy(deep=True)
    labeled_dataframe[label_column] = labels.to_numpy()
    return labeled_dataframe


def train_final_kmeans_model(
    prepared_dataset: PreparedDataset,
    n_clusters: int,
    random_state: int = DEFAULT_RANDOM_STATE,
    label_column: str = DEFAULT_CLUSTER_LABEL_COLUMN,
) -> KMeansTrainingResult:
    """
    Train the final K-Means model using the already scaled feature dataframe.
    """
    sample_count = int(len(prepared_dataset.scaled_feature_dataframe))
    validate_final_cluster_count(n_clusters=n_clusters, sample_count=sample_count)

    model = build_kmeans_model(n_clusters=n_clusters, random_state=random_state)
    predicted_labels = model.fit_predict(prepared_dataset.scaled_feature_dataframe)

    labels = pd.Series(
        predicted_labels,
        name=label_column,
        index=prepared_dataset.cleaned_dataframe.index,
    )

    labeled_dataframe = attach_cluster_labels(
        cleaned_dataframe=prepared_dataset.cleaned_dataframe,
        labels=labels,
        label_column=label_column,
    )

    cluster_sizes = (
        labels.value_counts()
        .sort_index()
        .to_dict()
    )
    cluster_sizes = {int(cluster_id): int(size) for cluster_id, size in cluster_sizes.items()}

    scaled_centroids_dataframe = pd.DataFrame(
        model.cluster_centers_,
        columns=prepared_dataset.scaled_feature_dataframe.columns.tolist(),
    )

    original_scale_centroids_array = prepared_dataset.scaler.inverse_transform(model.cluster_centers_)
    original_scale_centroids_dataframe = pd.DataFrame(
        original_scale_centroids_array,
        columns=prepared_dataset.feature_dataframe.columns.tolist(),
    )

    summary = KMeansTrainingSummary(
        n_clusters=n_clusters,
        random_state=random_state,
        inertia=float(model.inertia_),
        iteration_count=int(model.n_iter_),
        cluster_sizes=cluster_sizes,
        scaled_centroids=scaled_centroids_dataframe.round(4).to_dict(orient="records"),
        original_scale_centroids=original_scale_centroids_dataframe.round(4).to_dict(orient="records"),
    )

    return KMeansTrainingResult(
        model=model,
        labels=labels,
        labeled_dataframe=labeled_dataframe,
        summary=summary,
    )


def format_elbow_report(elbow_analysis: ElbowAnalysis) -> str:
    """
    Convert elbow-method output into a readable plain-text report.
    """
    lines: list[str] = [
        "ELBOW METHOD REPORT",
        "-" * 80,
        "Inertia is the total within-cluster error.",
        "Smaller is better, but adding more clusters almost always reduces it.",
        "The elbow is the point where the drop starts slowing down.",
        "",
        f"{'k':>5} | {'inertia':>15}",
        "-" * 80,
    ]

    for point in elbow_analysis.points:
        lines.append(f"{point.k:>5} | {point.inertia:>15.4f}")

    return "\n".join(lines)


def format_training_report(training_result: KMeansTrainingResult) -> str:
    """
    Convert final K-Means training output into a readable plain-text report.
    """
    summary = training_result.summary

    lines: list[str] = [
        "FINAL K-MEANS TRAINING REPORT",
        "-" * 80,
        f"Selected Clusters (k): {summary.n_clusters}",
        f"Random State: {summary.random_state}",
        f"Final Inertia: {summary.inertia:.4f}",
        f"Iterations Used: {summary.iteration_count}",
        "",
        "Cluster Sizes:",
    ]

    for cluster_id, cluster_size in summary.cluster_sizes.items():
        lines.append(f"  - Cluster {cluster_id}: {cluster_size}")

    lines.extend(
        [
            "",
            "Centroids on Original Feature Scale:",
        ]
    )

    for cluster_id, centroid in enumerate(summary.original_scale_centroids):
        lines.append(f"  - Cluster {cluster_id}: {centroid}")

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Build the command-line interface for this script.
    """
    parser = argparse.ArgumentParser(
        description="Run elbow analysis and optional final K-Means training for customer segmentation."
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
        help="Final cluster count for training. If omitted, only elbow analysis is run.",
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

    print(format_elbow_report(elbow_analysis))

    if arguments.k is not None:
        training_result = train_final_kmeans_model(
            prepared_dataset=prepared_dataset,
            n_clusters=arguments.k,
        )

        print()
        print(format_training_report(training_result))
        print("\nLABELED DATA PREVIEW")
        print("-" * 80)
        preview_columns = ["Age", "Annual Income (k$)", "Spending Score (1-100)", DEFAULT_CLUSTER_LABEL_COLUMN]
        available_preview_columns = [
            column_name
            for column_name in preview_columns
            if column_name in training_result.labeled_dataframe.columns
        ]
        print(training_result.labeled_dataframe[available_preview_columns].head(10).to_string(index=False))
    else:
        print()
        print("No final K-Means model was trained.")
        print("Reason: you did not provide --k.")
        print("Inspect the elbow report first, then rerun with a chosen value like: --k 5")