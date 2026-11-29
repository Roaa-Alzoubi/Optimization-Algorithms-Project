from pathlib import Path

import pandas as pd


INPUT_PATH = Path("data/processed/gas_sensor_drift_all_batches.csv")
OUTPUT_DIR = Path("data/scenarios")


def main():
    data = pd.read_csv(INPUT_PATH)

    historical = data[data["batch"].between(1, 5)].copy()
    future = data[data["batch"].between(6, 10)].copy()

    if set(historical["batch"].unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Historical batches are incomplete.")

    if set(future["batch"].unique()) != {6, 7, 8, 9, 10}:
        raise ValueError("Future batches are incomplete.")

    if set(historical.index) & set(future.index):
        raise ValueError("Data leakage detected between splits.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    historical_path = OUTPUT_DIR / "historical_batches_1_5.csv"
    future_path = OUTPUT_DIR / "future_batches_6_10.csv"

    historical.to_csv(historical_path, index=False)
    future.to_csv(future_path, index=False)

    print("Temporal split created successfully.")
    print(f"Historical records: {len(historical)}")
    print(f"Future records: {len(future)}")
    print(f"Historical file: {historical_path}")
    print(f"Future file: {future_path}")


if __name__ == "__main__":
    main()
