# File: src/segment_report.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_loader import load_customer_dataset
from preprocess import PreparedDataset, prepare_customer_segmentation_data
from train_kmeans import (
    DEFAULT_CLUSTER_LABEL_COLUMN,
    KMeansTrainingResult,
    train_final_kmeans_model,
)


DEFAULT_CLUSTER_SUMMARY_FILENAME = "cluster_summary.csv"
DEFAULT_SEGMENT_REPORT_FILENAME = "segment_report.md"


@dataclass(frozen=True)
class SegmentInsight:
    """Plain-language interpretation for one cluster."""

    cluster_id: int
    segment_name: str
    business_summary: str
    marketing_action: str
    evidence_line: str


def get_project_root() -> Path:
    """
    Return the project root directory.
    """
    return Path(__file__).resolve().parent.parent


def get_reports_output_dir() -> Path:
    """
    Return the reports output directory.
    """
    return get_project_root() / "outputs" / "reports"


def ensure_directory_exists(directory_path: Path) -> None:
    """
    Create the directory if it does not already exist.
    """
    directory_path.mkdir(parents=True, exist_ok=True)


def build_cluster_summary_dataframe(
    prepared_dataset: PreparedDataset,
    training_result: KMeansTrainingResult,
    label_column: str = DEFAULT_CLUSTER_LABEL_COLUMN,
) -> pd.DataFrame:
    """
    Build the numeric cluster summary table.

    This summary stays grounded in the actual clustering features:
    - age
    - annual income
    - spending score
    """
    labeled_dataframe = training_result.labeled_dataframe
    selected_raw_columns = prepared_dataset.summary.selected_raw_columns

    age_column = selected_raw_columns["age"]
    income_column = selected_raw_columns["annual_income"]
    spending_column = selected_raw_columns["spending_score"]

    grouped_dataframe = (
        labeled_dataframe.groupby(label_column)
        .agg(
            cluster_size=(label_column, "size"),
            average_age=(age_column, "mean"),
            average_annual_income=(income_column, "mean"),
            average_spending_score=(spending_column, "mean"),
            minimum_age=(age_column, "min"),
            maximum_age=(age_column, "max"),
            minimum_annual_income=(income_column, "min"),
            maximum_annual_income=(income_column, "max"),
            minimum_spending_score=(spending_column, "min"),
            maximum_spending_score=(spending_column, "max"),
        )
        .reset_index()
        .rename(columns={label_column: "cluster_id"})
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    total_customers = int(len(labeled_dataframe))
    grouped_dataframe.insert(
        2,
        "cluster_percentage",
        (grouped_dataframe["cluster_size"] / total_customers) * 100.0,
    )

    numeric_columns = [
        "cluster_percentage",
        "average_age",
        "average_annual_income",
        "average_spending_score",
    ]
    grouped_dataframe[numeric_columns] = grouped_dataframe[numeric_columns].round(2)

    return grouped_dataframe


def classify_band(value: float, low_threshold: float, high_threshold: float) -> str:
    """
    Classify a number into low, medium, or high using two thresholds.
    """
    if value <= low_threshold:
        return "low"
    if value >= high_threshold:
        return "high"
    return "medium"


def build_segment_name(income_band: str, spending_band: str) -> str:
    """
    Convert income and spending bands into a simple segment name.
    """
    segment_name_map = {
        ("high", "high"): "Premium Active Customers",
        ("high", "medium"): "Affluent Steady Customers",
        ("high", "low"): "Affluent Low-Engagement Customers",
        ("medium", "high"): "Mainstream High-Spenders",
        ("medium", "medium"): "Balanced Mainstream Customers",
        ("medium", "low"): "Cautious Mainstream Customers",
        ("low", "high"): "Value-Driven Enthusiastic Customers",
        ("low", "medium"): "Budget-Conscious Regular Customers",
        ("low", "low"): "Low-Value Low-Engagement Customers",
    }
    return segment_name_map[(income_band, spending_band)]


def build_age_description(age_band: str) -> str:
    """
    Convert the age band into a readable phrase.
    """
    if age_band == "low":
        return "younger on average"
    if age_band == "high":
        return "older on average"
    return "middle-aged on average"


def build_marketing_action(income_band: str, spending_band: str) -> str:
    """
    Generate a simple action recommendation from the income/spending pattern.
    """
    action_map = {
        ("high", "high"): (
            "Use loyalty rewards, premium bundles, VIP treatment, and retention campaigns."
        ),
        ("high", "medium"): (
            "Use premium cross-sell offers and personalized category expansion campaigns."
        ),
        ("high", "low"): (
            "Focus on conversion campaigns, premium trials, and targeted upsell offers."
        ),
        ("medium", "high"): (
            "Promote repeat-purchase rewards and cross-sell offers to grow basket size."
        ),
        ("medium", "medium"): (
            "Use broad loyalty campaigns, bundle offers, and general cross-sell promotions."
        ),
        ("medium", "low"): (
            "Use re-engagement offers and modest discounts to increase activity."
        ),
        ("low", "high"): (
            "Use value bundles, limited-time deals, and trend-driven promotions."
        ),
        ("low", "medium"): (
            "Use affordability-focused offers and practical bundle promotions."
        ),
        ("low", "low"): (
            "Use low-cost reactivation campaigns and entry-level offers carefully."
        ),
    }
    return action_map[(income_band, spending_band)]


def build_segment_insights(
    prepared_dataset: PreparedDataset,
    training_result: KMeansTrainingResult,
    cluster_summary_dataframe: pd.DataFrame,
) -> list[SegmentInsight]:
    """
    Turn numeric cluster profiles into plain-language business interpretations.

    Important honesty:
    These names are heuristics built from average feature values.
    They are interpretations, not ground truth labels from the dataset.
    """
    labeled_dataframe = training_result.labeled_dataframe
    selected_raw_columns = prepared_dataset.summary.selected_raw_columns

    age_column = selected_raw_columns["age"]
    income_column = selected_raw_columns["annual_income"]
    spending_column = selected_raw_columns["spending_score"]

    age_low = float(labeled_dataframe[age_column].quantile(0.33))
    age_high = float(labeled_dataframe[age_column].quantile(0.67))

    income_low = float(labeled_dataframe[income_column].quantile(0.33))
    income_high = float(labeled_dataframe[income_column].quantile(0.67))

    spending_low = float(labeled_dataframe[spending_column].quantile(0.33))
    spending_high = float(labeled_dataframe[spending_column].quantile(0.67))

    insights: list[SegmentInsight] = []

    for _, row in cluster_summary_dataframe.iterrows():
        cluster_id = int(row["cluster_id"])
        average_age = float(row["average_age"])
        average_income = float(row["average_annual_income"])
        average_spending = float(row["average_spending_score"])

        age_band = classify_band(average_age, age_low, age_high)
        income_band = classify_band(average_income, income_low, income_high)
        spending_band = classify_band(average_spending, spending_low, spending_high)

        segment_name = build_segment_name(income_band, spending_band)
        age_description = build_age_description(age_band)
        marketing_action = build_marketing_action(income_band, spending_band)

        business_summary = (
            f"This segment is {age_description}, has {income_band} income relative to the "
            f"overall customer base, and shows {spending_band} spending behavior."
        )

        evidence_line = (
            f"Average age = {average_age:.2f}, "
            f"average annual income = {average_income:.2f} k$, "
            f"average spending score = {average_spending:.2f}."
        )

        insights.append(
            SegmentInsight(
                cluster_id=cluster_id,
                segment_name=segment_name,
                business_summary=business_summary,
                marketing_action=marketing_action,
                evidence_line=evidence_line,
            )
        )

    return insights


def save_cluster_summary_csv(
    cluster_summary_dataframe: pd.DataFrame,
    output_filename: str = DEFAULT_CLUSTER_SUMMARY_FILENAME,
) -> Path:
    """
    Save the numeric cluster summary table as CSV.
    """
    output_directory = get_reports_output_dir()
    ensure_directory_exists(output_directory)

    output_path = output_directory / output_filename
    cluster_summary_dataframe.to_csv(output_path, index=False)
    return output_path


def dataframe_to_markdown_table(dataframe: pd.DataFrame) -> str:
    """
    Convert a dataframe into a simple Markdown table without extra dependencies.
    """
    headers = dataframe.columns.tolist()
    header_row = "| " + " | ".join(str(header) for header in headers) + " |"
    separator_row = "| " + " | ".join("---" for _ in headers) + " |"

    body_rows: list[str] = []
    for _, row in dataframe.iterrows():
        body_rows.append("| " + " | ".join(str(value) for value in row.tolist()) + " |")

    return "\n".join([header_row, separator_row, *body_rows])


def build_segment_report_markdown(
    prepared_dataset: PreparedDataset,
    training_result: KMeansTrainingResult,
    cluster_summary_dataframe: pd.DataFrame,
    segment_insights: list[SegmentInsight],
) -> str:
    """
    Build the final Markdown segment report.
    """
    selected_raw_columns = prepared_dataset.summary.selected_raw_columns
    feature_list = [
        selected_raw_columns["age"],
        selected_raw_columns["annual_income"],
        selected_raw_columns["spending_score"],
    ]

    markdown_lines: list[str] = [
        "# Customer Segmentation Report",
        "",
        "## Overview",
        "",
        "This report summarizes the final customer segments created with K-Means clustering.",
        "",
        f"- Selected number of clusters: **{training_result.summary.n_clusters}**",
        f"- Features used for clustering: **{', '.join(feature_list)}**",
        f"- Total customers analyzed: **{len(training_result.labeled_dataframe)}**",
        "",
        "## Important Note",
        "",
        "The segment names below are interpretation labels built from average cluster behavior.",
        "They are not ground-truth labels from the dataset.",
        "",
        "## Cluster Summary Table",
        "",
    ]

    summary_table_for_markdown = cluster_summary_dataframe[
        [
            "cluster_id",
            "cluster_size",
            "cluster_percentage",
            "average_age",
            "average_annual_income",
            "average_spending_score",
        ]
    ].copy()

    markdown_lines.append(dataframe_to_markdown_table(summary_table_for_markdown))
    markdown_lines.extend(
        [
            "",
            "## Segment Interpretations",
            "",
        ]
    )

    for insight in segment_insights:
        markdown_lines.extend(
            [
                f"### Cluster {insight.cluster_id} — {insight.segment_name}",
                "",
                f"- **Evidence:** {insight.evidence_line}",
                f"- **Interpretation:** {insight.business_summary}",
                f"- **Marketing Action:** {insight.marketing_action}",
                "",
            ]
        )

    return "\n".join(markdown_lines)


def save_segment_report_markdown(
    report_markdown: str,
    output_filename: str = DEFAULT_SEGMENT_REPORT_FILENAME,
) -> Path:
    """
    Save the segment report as a Markdown file.
    """
    output_directory = get_reports_output_dir()
    ensure_directory_exists(output_directory)

    output_path = output_directory / output_filename
    output_path.write_text(report_markdown, encoding="utf-8")
    return output_path


def format_segment_console_report(
    cluster_summary_path: Path,
    segment_report_path: Path,
    cluster_summary_dataframe: pd.DataFrame,
    segment_insights: list[SegmentInsight],
) -> str:
    """
    Build a readable console report for this script.
    """
    lines: list[str] = [
        "SEGMENT REPORT GENERATION",
        "-" * 80,
        f"Cluster Summary CSV Saved: {cluster_summary_path}",
        f"Segment Report Markdown Saved: {segment_report_path}",
        "",
        "SEGMENT OVERVIEW",
        "-" * 80,
    ]

    for insight in segment_insights:
        matching_row = cluster_summary_dataframe[
            cluster_summary_dataframe["cluster_id"] == insight.cluster_id
        ].iloc[0]

        lines.extend(
            [
                f"Cluster {insight.cluster_id}: {insight.segment_name}",
                f"  Size: {int(matching_row['cluster_size'])} customers ({float(matching_row['cluster_percentage']):.2f}%)",
                f"  {insight.evidence_line}",
                f"  Action: {insight.marketing_action}",
                "",
            ]
        )

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Build the command-line interface for segment reporting.
    """
    parser = argparse.ArgumentParser(
        description="Generate cluster summary and segment report files."
    )
    parser.add_argument(
        "--k",
        type=int,
        required=True,
        help="Final cluster count to use for K-Means training.",
    )
    return parser


if __name__ == "__main__":
    parser = build_argument_parser()
    arguments = parser.parse_args()

    raw_dataset = load_customer_dataset()
    prepared_dataset = prepare_customer_segmentation_data(raw_dataset)

    training_result = train_final_kmeans_model(
        prepared_dataset=prepared_dataset,
        n_clusters=arguments.k,
    )

    cluster_summary_dataframe = build_cluster_summary_dataframe(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
    )

    segment_insights = build_segment_insights(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
        cluster_summary_dataframe=cluster_summary_dataframe,
    )

    cluster_summary_path = save_cluster_summary_csv(cluster_summary_dataframe)
    segment_report_markdown = build_segment_report_markdown(
        prepared_dataset=prepared_dataset,
        training_result=training_result,
        cluster_summary_dataframe=cluster_summary_dataframe,
        segment_insights=segment_insights,
    )
    segment_report_path = save_segment_report_markdown(segment_report_markdown)

    print(
        format_segment_console_report(
            cluster_summary_path=cluster_summary_path,
            segment_report_path=segment_report_path,
            cluster_summary_dataframe=cluster_summary_dataframe,
            segment_insights=segment_insights,
        )
    )