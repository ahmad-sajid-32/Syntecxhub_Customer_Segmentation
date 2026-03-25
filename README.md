# Syntecxhub Customer Segmentation

A clean and reproducible machine learning project for **customer segmentation** using the **Mall Customers** dataset and **K-Means clustering**.

## Project Goal

The goal of this project is to group customers into meaningful segments based on their profile and spending behavior, then convert those segments into simple business actions.

This project was built to match the Syntecxhub Week 3 machine learning task requirements:

- use a customer dataset,
- clean and scale the features,
- use the elbow method to choose the number of clusters,
- apply K-Means clustering,
- visualize the clusters,
- profile the clusters,
- save cluster labels,
- and create a short report for each segment.

## Problem Statement

Businesses should not treat all customers the same way.

Some customers spend a lot.
Some customers earn more but spend less.
Some customers are younger and highly active.
Some customers may respond better to discounts, while others may respond better to premium offers.

This project uses clustering to discover those hidden groups automatically.

## Dataset

This project uses the **Mall Customers** dataset.

Dataset file path:

```text
data/raw/Mall Customers Dataset.csv
```

### Raw dataset columns

The dataset variant used in this project contains the following columns:

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)
- Satisfaction
- NOV
- Name
- Email address
- Occupation

### Columns used for clustering

This project intentionally uses only these three features for the baseline segmentation model:

- Age
- Annual Income (k$)
- Spending Score (1-100)

### Why the other columns were excluded

- `CustomerID` was excluded because it is only an identifier.
- `Gender` was excluded in the baseline model to keep the clustering purely numeric and task-focused.
- `Satisfaction` was excluded because it is an undocumented extra field in this dataset variant.
- `NOV` was excluded because it is an undocumented extra field in this dataset variant.
- `Name` was excluded because it is personally identifiable text.
- `Email address` was excluded because it is personally identifiable text.
- `Occupation` was excluded because it is free-text categorical data and not part of the locked baseline model.

## Final Modeling Decision

The final baseline segmentation model uses:

- **Age**
- **Annual Income (k$)**
- **Spending Score (1-100)**

The selected final number of clusters is:

- **k = 5**

### Why `k = 5` was selected

The elbow method showed a strong drop in inertia from lower cluster counts, and the curve became noticeably flatter after `k=5`.

That means `k=5` is a reasonable and defensible choice for this baseline customer segmentation project.

## Final Segment Results

The final model produced the following customer segments:

- **Cluster 0** — Budget-Conscious Regular Customers
- **Cluster 1** — Premium Active Customers
- **Cluster 2** — Value-Driven Enthusiastic Customers
- **Cluster 3** — Cautious Mainstream Customers
- **Cluster 4** — Affluent Low-Engagement Customers

### Final cluster sizes

- **Cluster 0:** 58 customers
- **Cluster 1:** 40 customers
- **Cluster 2:** 26 customers
- **Cluster 3:** 45 customers
- **Cluster 4:** 31 customers

## Final Project Structure

```text
Syntecxhub_Customer_Segmentation/
│
├── data/
│   ├── raw/
│   │   └── Mall Customers Dataset.csv
│   └── processed/
│       └── customer_segments.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train_kmeans.py
│   ├── visualize.py
│   ├── segment_report.py
│   └── main.py
│
├── outputs/
│   ├── plots/
│   │   ├── elbow_method.png
│   │   └── customer_clusters.png
│   └── reports/
│       ├── cluster_summary.csv
│       └── segment_report.md
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Implemented Workflow

This project is fully implemented as a clean pipeline.

### 1. Data Loading

The raw dataset is loaded from:

```text
data/raw/Mall Customers Dataset.csv
```

This step is handled by:

```text
src/data_loader.py
```

### 2. Data Inspection

The dataset is inspected for:

- shape,
- column names,
- data types,
- missing values,
- duplicate rows,
- and column mapping.

### 3. Data Cleaning

The preprocessing step:

- strips whitespace from raw column names,
- removes exact duplicate rows,
- selects only the locked clustering features,
- converts selected features to numeric form,
- validates missing values,
- and prepares the dataset for modeling.

This step is handled by:

```text
src/preprocess.py
```

### 4. Feature Scaling

The selected numeric features are scaled using `StandardScaler`.

This is necessary because K-Means uses distance, and larger numeric ranges can unfairly dominate the clustering if the data is not scaled.

### 5. Elbow Method

The elbow method is used to compare multiple values of `k` by measuring inertia.

This step is handled by:

```text
src/train_kmeans.py
src/visualize.py
```

### 6. Final K-Means Training

After choosing `k=5`, the final K-Means model is trained and each customer is assigned a cluster label.

### 7. Cluster Visualization

The project generates:

- an elbow plot,
- a final customer cluster scatter plot.

These visual outputs are saved in:

```text
outputs/plots/
```

### 8. Cluster Profiling

Each cluster is profiled using:

- cluster size,
- average age,
- average annual income,
- average spending score,
- minimum and maximum values.

### 9. Business Interpretation

Each cluster is converted into a plain-language customer segment and given a simple marketing action.

This step is handled by:

```text
src/segment_report.py
```

### 10. Full Pipeline Execution

The entire pipeline can be run from one main entrypoint:

```text
src/main.py
```

That script:

- loads the raw dataset,
- preprocesses it,
- runs elbow analysis,
- trains final K-Means,
- saves the labeled dataset,
- saves plots,
- saves the summary CSV,
- saves the Markdown segment report,
- and prints a full pipeline summary.

## Generated Output Files

The full pipeline generates these output files:

```text
data/processed/customer_segments.csv
outputs/plots/elbow_method.png
outputs/plots/customer_clusters.png
outputs/reports/cluster_summary.csv
outputs/reports/segment_report.md
```

## Source Files

### `src/data_loader.py`

Handles dataset loading, dataset inspection, and raw column resolution.

### `src/preprocess.py`

Handles cleaning, feature selection, numeric conversion, duplicate removal, and feature scaling.

### `src/train_kmeans.py`

Handles elbow analysis and final K-Means model training.

### `src/visualize.py`

Handles generation of the elbow plot and final cluster plot.

### `src/segment_report.py`

Handles cluster profiling, segment naming, marketing action generation, summary CSV export, and report generation.

### `src/main.py`

Handles full end-to-end pipeline execution.

## Dependencies

This project uses the following Python packages:

- numpy==2.3.4
- pandas==3.0.0
- scikit-learn==1.8.0
- matplotlib==3.10.8

These are listed in `requirements.txt`.

## Environment Setup

This project was developed in a Python virtual environment on Windows PowerShell.

### Create virtual environment

```powershell
python -m venv .venv
```

### Activate virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

## How to Run the Project

### Run the complete pipeline

```powershell
python .\src\main.py
```

### Run elbow analysis only

```powershell
python .\src\train_kmeans.py
```

### Run visualization with final clustering

```powershell
python .\src\visualize.py --k=5
```

### Generate the segment report only

```powershell
python .\src\segment_report.py --k=5
```

## Example Final Pipeline Output

When the full pipeline is run, it produces:

- selected `k = 5`,
- processed dataset with cluster labels and segment names,
- elbow plot,
- cluster visualization,
- cluster summary CSV,
- segment report Markdown file.

## Reproducibility Rules

This project follows a simple reproducibility rule:

- raw data stays untouched,
- processed outputs are saved separately,
- clustering steps are documented,
- and results are tied to clear business interpretation.

## Repository Notes

This repository is intentionally kept clean.

The following are ignored through `.gitignore`:

- virtual environment files,
- Python cache files,
- raw dataset files,
- processed data files,
- generated plots,
- generated reports,
- editor junk files.

That means the repository focuses on **source code and project documentation**, not machine-specific clutter.

## Development Status

Current status:

- project folder structure created,
- virtual environment created,
- Kaggle dataset downloaded,
- `requirements.txt` created and installed,
- `.gitignore` created,
- `README.md` finalized,
- `src/data_loader.py` completed,
- `src/preprocess.py` completed,
- `src/train_kmeans.py` completed,
- `src/visualize.py` completed,
- `src/segment_report.py` completed,
- `src/main.py` completed,
- full pipeline executed successfully,
- all expected output files generated successfully.

## Internship Context

This project is being developed by \*\*Ahmad Sajid\*\* as part of the **Syntecxhub Machine Learning Internship** Week 3 task on \*\*Customer Segmentation\*\*.
