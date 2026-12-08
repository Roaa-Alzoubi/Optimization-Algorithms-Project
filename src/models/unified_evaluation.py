from pathlib import Path
import json
import sys
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(str(Path(__file__).resolve().parent))
import ga_optimizer

DATA_DIR = Path("data/modeling")
SCENARIO_DIR = Path("data/scenarios")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/modeling")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"feature_{i}" for i in range(1, 129)]

BASELINE = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
}


def load_best_params(filename):
    return json.loads((REPORT_DIR / filename).read_text())["best_params"]


def evaluate_split(params, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model = RandomForestClassifier(
        **params,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    train_sec = round(time.perf_counter() - t0, 4)

    preds = model.predict(X_te)
    return model, {
        "accuracy": round(float(accuracy_score(y_te, preds)), 6),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 6),
        "train_time_sec": train_sec,
    }


def main():
    if not (REPORT_DIR / "ga_best_result.json").exists():
        print("Running GA Optimizer first...")
        ga_optimizer.main()

    configs = {
        "Baseline": BASELINE,
        "PSO": load_best_params("pso_best_result.json"),
        "SA": load_best_params("sa_best_result.json"),
        "GA": load_best_params("ga_best_result.json"),
    }

    splits = [
        ("Standard_Test_Split", DATA_DIR / "train.csv", DATA_DIR / "test.csv"),
        ("Temporal_Drift_1_5_to_6_10", SCENARIO_DIR / "historical_batches_1_5.csv", SCENARIO_DIR / "future_batches_6_10.csv"),
        ("PX_Feature_Shift", SCENARIO_DIR / "px_shift_historical.csv", SCENARIO_DIR / "px_shift_future.csv"),
    ]

    all_rows = []
    for split_name, train_path, test_path in splits:
        if not (train_path.exists() and test_path.exists()):
            continue
        tr_df = pd.read_csv(train_path)
        te_df = pd.read_csv(test_path)
        X_tr, y_tr = tr_df[FEATURES], tr_df["label"]
        X_te, y_te = te_df[FEATURES], te_df["label"]

        for model_name, params in configs.items():
            model, metrics = evaluate_split(params, X_tr, y_tr, X_te, y_te)
            if split_name == "Standard_Test_Split" and model_name == "GA":
                joblib.dump(model, MODEL_DIR / "ga_final.joblib")
            all_rows.append({"scenario": split_name, "model": model_name, **metrics})

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(REPORT_DIR / "m5_unified_comparison.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
