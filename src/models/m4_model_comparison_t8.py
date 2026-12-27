"""
Member 4 - Task 8: compare candidate classifiers and choose the one used
in the optimization and XAI tasks.

Models: Random Forest, XGBoost, SVM (RBF), Logistic Regression, kNN, MLP.
Feature sets: all 128 features and the 17 GA-selected features (T6).
Data: historical scenario S0 only. The model is CHOSEN by validation
macro-F1. The historical test split is reported but never used to choose.

Outputs:
  results/tables/T8_full_comparison.csv  (incl. per-class recall on the historical test)
  results/figures/T8_model_comparison.png

Usage (from project root):
  python src/models/m4_model_comparison_t8.py
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

SEED = 42
XAI_DIR = ROOT / "xai_datasets"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
GAS = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def ga_feature_idx():
    """GA-selected features, read from the existing SHAP table header."""
    header = pd.read_csv(XAI_DIR / "S0_baseline_train_shap.csv", nrows=0).columns
    names = [c[len("shap_"):] for c in header if c.startswith("shap_")]
    all_names = list(common.get_scenario("S0_baseline", ROOT)["feature_names"])
    return [all_names.index(n) for n in names]


def models():
    # Scalers are fitted inside each pipeline on training data only.
    return {
        "RandomForest": RandomForestClassifier(200, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 random_state=SEED, n_jobs=-1, verbosity=0),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale",
                                                       random_state=SEED)),
        "LogisticRegression": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=3000)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True,
            random_state=SEED)),
    }


def scores(y, pred, prefix):
    return {
        f"{prefix}_accuracy": round(accuracy_score(y, pred), 4),
        f"{prefix}_precision": round(precision_score(y, pred, average="macro",
                                                     zero_division=0), 4),
        f"{prefix}_recall": round(recall_score(y, pred, average="macro",
                                               zero_division=0), 4),
        f"{prefix}_macro_f1": round(f1_score(y, pred, average="macro",
                                             zero_division=0), 4),
    }


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    feature_sets = {"all_128": None, "ga_17": ga_feature_idx()}

    rows = []
    for fs_name, idx in feature_sets.items():
        s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=idx)
        enc = LabelEncoder().fit(s0["y_train"])  # XGBoost needs labels 0..K-1
        ytr = enc.transform(s0["y_train"])
        for name, model in models().items():
            t0 = time.time()
            model.fit(s0["X_train"], ytr)
            fit_s = time.time() - t0
            row = {"feature_set": fs_name, "n_features": s0["X_train"].shape[1],
                   "model": name, "fit_seconds": round(fit_s, 2)}
            for part, prefix in [("val", "val"), ("test", "hist_test")]:
                if f"X_{part}" in s0:
                    pred = enc.inverse_transform(model.predict(s0[f"X_{part}"]))
                    row.update(scores(s0[f"y_{part}"], pred, prefix))
                    if part == "test":
                        y = np.asarray(s0["y_test"])
                        off = int(min(y.min(), np.min(s0["y_train"])))
                        for lab in enc.classes_:
                            m = y == lab
                            name_c = GAS[int(lab) - off] if 0 <= int(lab) - off < 6 else lab
                            row[f"hist_test_recall_{name_c}"] = (
                                round(float((pred[m] == lab).mean()), 4) if m.any() else None)
            rows.append(row)
            print(f"{fs_name:8s} {name:18s} val F1={row['val_macro_f1']:.4f}  "
                  f"fit {fit_s:.1f}s")

    res = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    res.to_csv(TAB_DIR / "T8_full_comparison.csv", index=False)

    pivot = res.pivot(index="model", columns="feature_set", values="val_macro_f1")
    pivot = pivot.loc[pivot.max(axis=1).sort_values().index]
    ax = pivot.plot.barh(figsize=(8, 5), color=["#9bbbd9", "#3b6ea5"])
    ax.set_xlabel("Validation macro-F1 (S0)")
    ax.set_xlim(max(0, pivot.min().min() - 0.05), 1.0)
    ax.set_title("T8: classifier comparison")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "T8_model_comparison.png", dpi=150)

    best = res.iloc[0]
    print(f"\nBest by validation macro-F1: {best['model']} on {best['feature_set']} "
          f"(val F1 {best['val_macro_f1']}, hist-test F1 {best['hist_test_macro_f1']})")
    print(f"Saved {TAB_DIR / 'T8_full_comparison.csv'}")


if __name__ == "__main__":
    main()
