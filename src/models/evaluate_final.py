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

DATA_DIR = Path("data/modeling")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/modeling")

FEATURES = [f"feature_{i}" for i in range(1, 129)]

BASELINE = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
}

def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df[FEATURES]
    y_train = train_df["label"]

    X_test = test_df[FEATURES]
    y_test = test_df["label"]

    pso = json.loads(
        (REPORT_DIR / "pso_best_result.json").read_text()
    )["best_params"]

    sa = json.loads(
        (REPORT_DIR / "sa_best_result.json").read_text()
    )["best_params"]

    configurations = {
        "Baseline": BASELINE,
        "PSO": pso,
        "SA": sa,
    }

    results = []
    recall_results = []
    confusion_results = []

    for name, params in configurations.items():
        print(f"Training {name}...")

        model = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "macro_f1": f1_score(
                y_test, predictions, average="macro"
            ),
            "weighted_f1": f1_score(
                y_test, predictions, average="weighted"
            ),
        })

        recalls = recall_score(
            y_test,
            predictions,
            labels=sorted(y_train.unique()),
            average=None,
            zero_division=0,
        )

        for label, recall in zip(sorted(y_train.unique()), recalls):
            recall_results.append({
                "model": name,
                "label": int(label),
                "recall": float(recall),
            })

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=sorted(y_train.unique()),
        )

        confusion_df = pd.DataFrame(
            matrix,
            index=sorted(y_train.unique()),
            columns=sorted(y_train.unique()),
        )
        confusion_df.index.name = "actual_label"

        confusion_df.to_csv(
            REPORT_DIR / f"{name.lower()}_test_confusion_matrix.csv"
        )

        joblib.dump(
            model,
            MODEL_DIR / f"{name.lower()}_final.joblib",
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        REPORT_DIR / "final_model_comparison.csv",
        index=False,
    )

    pd.DataFrame(recall_results).to_csv(
        REPORT_DIR / "final_per_class_recall.csv",
        index=False,
    )

    print("\nFinal Test Results")
    print("=" * 45)
    print(results_df.to_string(index=False))

    print("\nSaved final models and reports.")

if __name__ == "__main__":
    main()
