from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = Path("data/processed/gas_sensor_drift_all_batches.csv")
REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("results/figures")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / filename}")


def main():
    data = pd.read_csv(DATA_PATH)

    # 1. Overall class distribution
    plt.figure(figsize=(9, 5))
    sns.countplot(data=data, x="label")
    plt.title("Overall Class Distribution")
    plt.xlabel("Class Label")
    plt.ylabel("Number of Records")
    save_figure("class_distribution.png")

    # 2. Number of records in each batch
    plt.figure(figsize=(10, 5))
    batch_counts = data["batch"].value_counts().sort_index()
    sns.barplot(x=batch_counts.index, y=batch_counts.values)
    plt.title("Number of Records per Batch")
    plt.xlabel("Batch")
    plt.ylabel("Number of Records")
    save_figure("records_per_batch.png")

    # 3. Class distribution across batches
    plt.figure(figsize=(12, 6))
    class_by_batch = pd.crosstab(data["batch"], data["label"])
    class_by_batch.plot(kind="bar", stacked=True, figsize=(12, 6))
    plt.title("Class Distribution Across Batches")
    plt.xlabel("Batch")
    plt.ylabel("Number of Records")
    plt.legend(title="Class Label")
    save_figure("class_distribution_by_batch.png")

    # 4. Features with the highest standard deviation
    feature_summary = pd.read_csv(REPORTS_DIR / "feature_summary.csv")
    top_features = feature_summary.nlargest(15, "std")

    plt.figure(figsize=(11, 6))
    sns.barplot(data=top_features, x="std", y="feature")
    plt.title("Top 15 Features by Standard Deviation")
    plt.xlabel("Standard Deviation")
    plt.ylabel("Feature")
    save_figure("top_features_std.png")

    # 5. Features with the highest IQR outlier percentages
    outlier_summary = pd.read_csv(REPORTS_DIR / "outlier_summary.csv")
    top_outliers = outlier_summary.nlargest(15, "percentage")

    plt.figure(figsize=(11, 6))
    sns.barplot(data=top_outliers, x="percentage", y="feature")
    plt.title("Top 15 Features by IQR Outlier Percentage")
    plt.xlabel("Outlier Percentage (%)")
    plt.ylabel("Feature")
    save_figure("top_features_outliers.png")

    print("\nEDA visualization completed successfully.")


if __name__ == "__main__":
    main()
