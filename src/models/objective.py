import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/modeling/train.csv"

FEATURES = [f"feature_{i}" for i in range(1, 129)]

def load_validation_data():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["label"]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )


def evaluate_params(params):
    X_train, X_val, y_train, y_val = load_validation_data()

    model = RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=params["max_depth"],
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"],
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    return float(
        f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )
    )


if __name__ == "__main__":
    baseline_params = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    }

    score = evaluate_params(baseline_params)

    print("Shared evaluation function is working.")
    print(f"Baseline Macro F1: {score:.6f}")
