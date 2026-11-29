from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data/modeling")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/modeling")

FEATURES = [f"feature_{i}" for i in range(1, 129)]

def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    X = train_df[FEATURES]
    y = train_df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("Training Baseline Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics = {
        "model": "RandomForestClassifier",
        "accuracy": float(accuracy_score(y_val, predictions)),
        "macro_f1": float(
            f1_score(y_val, predictions, average="macro")
        ),
        "weighted_f1": float(
            f1_score(y_val, predictions, average="weighted")
        ),
        "validation_records": int(len(y_val)),
        "training_records": int(len(y_train)),
    }

    labels = sorted(y.unique())

    recalls = recall_score(
        y_val,
        predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )

    recall_df = pd.DataFrame({
        "label": labels,
        "recall": recalls,
    })

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=labels,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )
    confusion_df.index.name = "actual_label"

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        MODEL_DIR / "baseline_random_forest_validation.joblib",
    )

    with (REPORT_DIR / "baseline_validation_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=4)

    recall_df.to_csv(
        REPORT_DIR / "baseline_per_class_recall.csv",
        index=False,
    )

    confusion_df.to_csv(
        REPORT_DIR / "baseline_confusion_matrix.csv",
    )

    print("\nBaseline Validation Results")
    print("=" * 45)
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nPer-class recall:")
    print(recall_df.to_string(index=False))

    print("\nSaved reports in:", REPORT_DIR)
    print("Saved model in:", MODEL_DIR)

if __name__ == "__main__":
    main()
