import json
from pathlib import Path

import joblib
import pandas as pd
from preprocessing import (
    FEATURE_COLUMNS,
    fit_transform_features,
    validate_data,
)

DATA_DIR = Path("data/modeling")
OUTPUT_DIR = Path("data/modeling/scaled")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/preprocessing")


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    validate_data(train_df)
    validate_data(test_df)

    train_scaled, test_scaled, scaler = fit_transform_features(
        train_df,
        test_df,
        method="standard",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_output = train_df.copy()
    test_output = test_df.copy()

    train_output[FEATURE_COLUMNS] = train_scaled
    test_output[FEATURE_COLUMNS] = test_scaled

    train_output.to_csv(OUTPUT_DIR / "train_scaled.csv", index=False)
    test_output.to_csv(OUTPUT_DIR / "test_scaled.csv", index=False)

    joblib.dump(scaler, MODEL_DIR / "standard_scaler.joblib")

    report = {
        "scaler": "StandardScaler",
        "fit_on": "training_data_only",
        "transformed": ["training_data", "test_data"],
        "features_scaled": len(FEATURE_COLUMNS),
        "training_records": len(train_df),
        "test_records": len(test_df),
        "missing_values_before_scaling": {
            "train": int(train_df.isna().sum().sum()),
            "test": int(test_df.isna().sum().sum()),
        },
        "original_files_preserved": True,
    }

    with (REPORT_DIR / "scaling_report.json").open("w") as file:
        json.dump(report, file, indent=4)

    print("Scaling completed successfully.")
    print("Scaler fitted on training data only.")
    print("Saved:", OUTPUT_DIR / "train_scaled.csv")
    print("Saved:", OUTPUT_DIR / "test_scaled.csv")
    print("Saved:", MODEL_DIR / "standard_scaler.joblib")
    print("Saved:", REPORT_DIR / "scaling_report.json")


if __name__ == "__main__":
    main()
