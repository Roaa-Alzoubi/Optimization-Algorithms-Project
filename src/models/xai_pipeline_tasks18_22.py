import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402

SEED = 42


def generate_shap_datasets(feature_idx=None, n_sample=None):
    import shap

    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=feature_idx)
    Xtr, ytr = s0["X_train"], s0["y_train"]

    t0 = time.time()
    clf = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    fit_s = round(time.time() - t0, 2)
    print(f"Fitted RF-200 in {fit_s}s. Explaining with TreeExplainer...")

    explainer = shap.TreeExplainer(clf)
    scenarios = common.list_scenarios(ROOT)
    xai_dir = ROOT / "xai_datasets"
    xai_dir.mkdir(parents=True, exist_ok=True)

    for sc_name in scenarios:
        sc = common.get_scenario(sc_name, ROOT, feature_idx=feature_idx)
        for part in ["train", "val", "test"]:
            k_x = f"X_{part}"
            if k_x not in sc:
                continue
            X = sc[k_x]
            y = sc[f"y_{part}"]
            if n_sample is not None and len(X) > n_sample:
                idx = np.random.default_rng(SEED).choice(len(X), size=n_sample, replace=False)
                X, y = X[idx], y[idx]

            sv = explainer.shap_values(X)
            # TreeExplainer for multi-class returns list of (N, D) or (N, D, C)
            if isinstance(sv, list):
                sv_arr = np.mean([np.abs(s) for s in sv], axis=0)  # Mean absolute attribution across classes
            elif sv.ndim == 3:
                sv_arr = np.mean(np.abs(sv), axis=-1)
            else:
                sv_arr = sv

            cols = [f"shap_{fn}" for fn in sc["feature_names"]]
            df = pd.DataFrame(sv_arr, columns=cols)
            df["target_label"] = y
            fname = f"{sc_name}_{part}_shap.csv"
            df.to_csv(xai_dir / fname, index=False)
            print(f"Saved {fname} (shape {df.shape})")


def run_xai_pipeline(xai_dir=None):
    if xai_dir is None:
        xai_dir = ROOT / "xai_datasets"
    else:
        xai_dir = Path(xai_dir)

    tr_file = xai_dir / "S0_baseline_train_shap.csv"
    va_file = xai_dir / "S0_baseline_val_shap.csv"
    if not tr_file.exists():
        print(f"Notice: {tr_file} not found. Member 4 has not generated SHAP datasets yet.")
        print("To generate them, run: python src/models/xai_pipeline_tasks18_22.py --generate-shap")
        return

    tr = pd.read_csv(tr_file)
    va = pd.read_csv(va_file)
    Xtr = tr.drop(columns=["target_label"]).values
    ytr = tr["target_label"].values
    Xva = va.drop(columns=["target_label"]).values
    yva = va["target_label"].values

    # Task 18: Retrain on SHAP features (Baseline RF-200)
    clf_ret = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    # Task 19: Apply PSO optimization to tune classifier trained on SHAP dataset
    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, bf, _ = hpo.pso(obj, 6, 36, seed=SEED)
    opt_params = hpo.decode_rf(bx)
    clf_opt = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    # Task 20: Evaluate on later test records for all scenarios
    results = []
    scenarios = common.list_scenarios(ROOT)
    for sc in scenarios:
        te_file = xai_dir / f"{sc}_test_shap.csv"
        if not te_file.exists():
            continue
        te = pd.read_csv(te_file)
        Xte = te.drop(columns=["target_label"]).values
        yte = te["target_label"].values

        for name, clf, params in [("XAI-based retrained", clf_ret, {"n_estimators": 200}),
                                  ("XAI-based optimized", clf_opt, opt_params)]:
            preds = clf.predict(Xte)
            summ, _ = common.evaluate_predictions(yte, preds)
            results.append({
                "scenario": sc, "model": name, "accuracy": round(summ["accuracy"], 4),
                "macro_f1": round(summ["macro_f1"], 4), "params": json.dumps(params)
            })

    res_df = pd.DataFrame(results)
    out_p = ROOT / "results/tables/T22_xai_models_evaluation.csv"
    res_df.to_csv(out_p, index=False)
    print(f"Saved XAI evaluation to {out_p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-shap", action="store_true", help="Generate SHAP datasets via TreeExplainer")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample limit per split for speed")
    args = parser.parse_args()

    if args.generate_shap:
        generate_shap_datasets(feature_idx=common.load_selected_features(ROOT), n_sample=args.sample)
    run_xai_pipeline()
