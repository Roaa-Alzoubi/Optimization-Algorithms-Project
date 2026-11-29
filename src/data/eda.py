from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = Path("data/processed/gas_sensor_drift_all_batches.csv")
REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("results/figures")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data():
    """Load and validate the processed Gas Sensor Drift dataset."""
    data = pd.read_csv(DATA_PATH)

    feature_columns = [
        column for column in data.columns
        if column.startswith("feature_")
    ]

    if len(feature_columns) != 128:
        raise ValueError(
            f"Expected 128 features, found {len(feature_columns)}."
        )

    if data["label"].isna().any() or data["batch"].isna().any():
        raise ValueError("Missing labels or batch values detected.")

    if not np.isfinite(data[feature_columns].to_numpy()).all():
        raise ValueError("Non-finite feature values detected.")

    if len(data) != 13910:
        raise ValueError(
            f"Expected 13910 records, found {len(data)}."
        )

    print(f"Loaded {len(data):,} records.")
    print(f"Features: {len(feature_columns)}")
    print(f"Classes: {sorted(data['label'].unique())}")
    print(f"Batches: {sorted(data['batch'].unique())}")

    return data, feature_columns

def generate_reports(data, feature_columns):
    """Generate reproducible dataset summary reports."""

    # 1. Class distribution across batches
    class_by_batch = (
        data.groupby(["batch", "label"])
        .size()
        .reset_index(name="record_count")
        .rename(columns={"label": "class_label"})
    )

    class_by_batch.to_csv(
        REPORTS_DIR / "class_distribution_by_batch.csv",
        index=False
    )

    # 2. Feature statistical summary
    feature_summary = data[feature_columns].agg(
        ["min", "max", "mean", "std"]
    ).T.reset_index()

    feature_summary.columns = [
        "feature", "min", "max", "mean", "std"
    ]

    feature_summary.to_csv(
        REPORTS_DIR / "feature_summary.csv",
        index=False
    )

    # 3. IQR outlier summary
    q1 = data[feature_columns].quantile(0.25)
    q3 = data[feature_columns].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_counts = (
        (data[feature_columns] < lower)
        | (data[feature_columns] > upper)
    ).sum()

    outlier_summary = pd.DataFrame({
        "feature": feature_columns,
        "outliers": [
            int(outlier_counts[column])
            for column in feature_columns
        ],
        "percentage": [
            float(outlier_counts[column] / len(data) * 100)
            for column in feature_columns
        ]
    })

    outlier_summary.to_csv(
        REPORTS_DIR / "outlier_summary.csv",
        index=False
    )

    print("Generated all three EDA reports.")


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {FIGURES_DIR / filename}")


def generate_figures(data, feature_columns):
    # 1. Overall class distribution
    plt.figure(figsize=(9, 5))
    sns.countplot(data=data, x="label")
    plt.title("Overall Class Distribution")
    plt.xlabel("Class Label")
    plt.ylabel("Number of Records")
    save_figure("class_distribution.png")

    # 2. Records per batch
    plt.figure(figsize=(10, 5))
    batch_counts = data["batch"].value_counts().sort_index()

    sns.barplot(
        x=batch_counts.index,
        y=batch_counts.values
    )

    plt.title("Number of Records per Batch")
    plt.xlabel("Batch")
    plt.ylabel("Number of Records")
    save_figure("records_per_batch.png")

    # 3. Class distribution across batches
    plt.figure(figsize=(12, 6))
    class_by_batch = pd.crosstab(
        data["batch"],
        data["label"]
    )

    class_by_batch.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 6)
    )

    plt.title("Class Distribution Across Batches")
    plt.xlabel("Batch")
    plt.ylabel("Number of Records")
    plt.legend(title="Class Label")
    save_figure("class_distribution_by_batch.png")

    # 4. Top features by standard deviation
    feature_std = (
        data[feature_columns]
        .std()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    feature_std.columns = ["feature", "std"]

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=feature_std,
        x="std",
        y="feature"
    )

    plt.title("Top 15 Features by Standard Deviation")
    plt.xlabel("Standard Deviation")
    plt.ylabel("Feature")
    save_figure("top_features_std.png")

    # 5. Top features by IQR outlier percentage
    outlier_summary = pd.read_csv(
        REPORTS_DIR / "outlier_summary.csv"
    )

    top_outliers = outlier_summary.nlargest(
        15,
        "percentage"
    )

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=top_outliers,
        x="percentage",
        y="feature"
    )

    plt.title("Top 15 Features by IQR Outlier Percentage")
    plt.xlabel("Outlier Percentage (%)")
    plt.ylabel("Feature")
    save_figure("top_features_outliers.png")

    # 6. Correlation heatmap for the first 20 features
    selected_features = feature_columns[:20]

    plt.figure(figsize=(14, 10))
    correlation = data[selected_features].corr()

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        square=True
    )

    plt.title("Feature Correlation Heatmap (First 20 Features)")
    save_figure("feature_correlation_heatmap.png")


def main():
    data, feature_columns = load_data()

    generate_reports(data, feature_columns)
    generate_figures(data, feature_columns)

    print("\nEDA analysis completed successfully.")


if __name__ == "__main__":
    main()

