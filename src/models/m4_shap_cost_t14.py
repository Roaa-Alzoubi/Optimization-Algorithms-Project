"""
Member 4 - SHAP cost: how much does GA feature selection reduce the cost of
XAI? This is the core idea of the project.

The same PSO-optimized Random Forest (T13) is trained on S0 with all 128
features and with the 17 GA features. TreeExplainer is then timed on the same
S0 test records. Each measurement is repeated 3 times and the median is kept.

Memory: peak Python/NumPy allocation during SHAP (tracemalloc) and the size of
the SHAP output array (records x features x classes x 8 bytes).

Output: results/tables/T14_shap_cost.csv

Usage (from project root):
  python src/models/m4_shap_cost_t14.py
"""
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from m4_signed_shap_t14 import TAB_DIR, ga_feature_idx, load_params, rf  # noqa: E402

REPEATS = 3


def measure(params, s0):
    Xtr, ytr = np.asarray(s0["X_train"]), np.asarray(s0["y_train"])
    Xte, yte = np.asarray(s0["X_test"]), np.asarray(s0["y_test"])
    t0 = time.perf_counter()
    model = rf(params).fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0

    times, peaks = [], []
    for _ in range(REPEATS):
        tracemalloc.start()
        t0 = time.perf_counter()
        sv = shap.TreeExplainer(model).shap_values(Xte)
        times.append(time.perf_counter() - t0)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    return {
        "n_features": Xtr.shape[1],
        "n_explained_records": len(Xte),
        "fit_seconds": round(fit_s, 2),
        "shap_seconds_median": round(float(np.median(times)), 2),
        "shap_ms_per_record": round(1000 * float(np.median(times)) / len(Xte), 3),
        "shap_peak_memory_mb": round(float(np.median(peaks)) / 2**20, 1),
        "shap_output_mb": round(sv.nbytes / 2**20, 2),
        "hist_test_macro_f1": round(f1_score(yte, model.predict(Xte),
                                             average="macro", zero_division=0), 4),
    }


def main():
    params, tag = load_params()
    rows = []
    for name, idx in [("all_128", None), ("ga_17", ga_feature_idx())]:
        s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=idx)
        row = {"feature_set": name, "explainer": tag, **measure(params, s0)}
        rows.append(row)
        print(f"{name:8s} SHAP {row['shap_seconds_median']}s "
              f"({row['shap_ms_per_record']} ms/record), peak "
              f"{row['shap_peak_memory_mb']} MB, output {row['shap_output_mb']} MB, "
              f"test F1 {row['hist_test_macro_f1']}")

    res = pd.DataFrame(rows)
    full, ga = res.iloc[0], res.iloc[1]
    res["time_vs_128"] = (res["shap_seconds_median"] / full["shap_seconds_median"]).round(3)
    res["memory_vs_128"] = (res["shap_peak_memory_mb"] / full["shap_peak_memory_mb"]).round(3)
    res.to_csv(TAB_DIR / "T14_shap_cost.csv", index=False)
    print(f"\nGA-17 SHAP time = {ga['shap_seconds_median'] / full['shap_seconds_median']:.0%} "
          f"of 128 features, output size = {ga['shap_output_mb'] / full['shap_output_mb']:.0%}")
    print(f"Saved {TAB_DIR / 'T14_shap_cost.csv'}")


if __name__ == "__main__":
    main()
