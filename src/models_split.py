from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/scenarios/historical_batches_1_5.csv")
OUTPUT_DIR = Path("data/modeling")

def main():
    df = pd.read_csv(INPUT_PATH)

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.csv"
    test_path = OUTPUT_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Modeling split created successfully.")
    print("=" * 45)
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    print("\nTraining class distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nTesting class distribution:")
    print(test_df["label"].value_counts().sort_index())

    print("\nFiles saved:")
    print(train_path)
    print(test_path)

if __name__ == "__main__":
    main()
