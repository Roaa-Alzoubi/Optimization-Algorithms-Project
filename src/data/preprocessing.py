from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


RAW_DATA_DIR = Path("data/raw/gas_sensor_drift/Dataset")
PROCESSED_DATA_DIR = Path("data/processed")

FEATURE_COLUMNS = [f"feature_{i}" for i in range(1, 129)]
LABEL_COLUMN = "label"


def load_batch(file_path: Path) -> pd.DataFrame:
    """Load one Gas Sensor Drift batch while preserving its original labels."""

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if not parts:
                continue

            label = int(parts[0])
            features = {}

            for item in parts[1:]:
                index, value = item.split(":", maxsplit=1)
                features[f"feature_{int(index)}"] = float(value)

            if len(features) != 128:
                raise ValueError(
                    f"{file_path}, line {line_number}: "
                    f"expected 128 features, found {len(features)}"
                )

            if set(features) != set(FEATURE_COLUMNS):
                raise ValueError(
                    f"{file_path}, line {line_number}: "
                    "feature indices are incomplete or incorrect"
                )

            records.append({
                LABEL_COLUMN: label,
                **features,
            })

    return pd.DataFrame(records, columns=[LABEL_COLUMN, *FEATURE_COLUMNS])


def load_all_batches() -> pd.DataFrame:
    """Load all batches and preserve their original batch identifiers."""

    frames = []

    for batch_number in range(1, 11):
        file_path = RAW_DATA_DIR / f"batch{batch_number}.dat"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset batch not found: {file_path}")

        batch_df = load_batch(file_path)
        batch_df.insert(0, "batch", batch_number)
        frames.append(batch_df)

        print(f"Loaded batch{batch_number}: {len(batch_df)} records")

    data = pd.concat(frames, ignore_index=True)

    if len(data) != 13910:
        raise ValueError(
            f"Expected 13910 records, but loaded {len(data)}"
        )

    return data


def validate_data(data: pd.DataFrame) -> None:
    """Validate the loaded dataset without modifying its values."""

    expected_columns = ["batch", LABEL_COLUMN, *FEATURE_COLUMNS]

    if list(data.columns) != expected_columns:
        raise ValueError("Unexpected dataset columns")

    if data.isnull().any().any():
        raise ValueError("Missing values detected")

    if not np.isfinite(
        data[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid or non-finite feature values detected")

    if not data[LABEL_COLUMN].isin(range(1, 7)).all():
        raise ValueError("Unexpected class labels detected")

    if not data["batch"].isin(range(1, 11)).all():
        raise ValueError("Unexpected batch identifiers detected")


def create_scaler(method: str = "standard"):
    """Create a scaler. Fit it only on the training data."""

    if method == "standard":
        return StandardScaler()

    if method == "robust":
        return RobustScaler()

    raise ValueError("method must be 'standard' or 'robust'")


def fit_transform_features(
    train_data: pd.DataFrame,
    other_data: pd.DataFrame,
    method: str = "standard",
):
    """
    Fit the scaler on training features only, then transform both datasets.
    Labels and batch identifiers are not scaled.
    """

    scaler = create_scaler(method)

    X_train = scaler.fit_transform(train_data[FEATURE_COLUMNS])
    X_other = scaler.transform(other_data[FEATURE_COLUMNS])

    train_scaled = pd.DataFrame(
        X_train,
        columns=FEATURE_COLUMNS,
        index=train_data.index,
    )

    other_scaled = pd.DataFrame(
        X_other,
        columns=FEATURE_COLUMNS,
        index=other_data.index,
    )

    return train_scaled, other_scaled, scaler


def save_raw_processed_copy(data: pd.DataFrame) -> Path:
    """Save the validated, unscaled dataset while preserving batch and labels."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DATA_DIR / "gas_sensor_drift_all_batches.csv"
    data.to_csv(output_path, index=False)

    return output_path


def main():
    data = load_all_batches()
    validate_data(data)

    output_path = save_raw_processed_copy(data)

    print("\nDataset validation passed.")
    print(f"Total records: {len(data)}")
    print(f"Total features: {len(FEATURE_COLUMNS)}")
    print(f"Classes: {sorted(data[LABEL_COLUMN].unique())}")
    print(f"Batches: {sorted(data['batch'].unique())}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
