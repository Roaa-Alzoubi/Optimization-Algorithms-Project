import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402

SEED = 42


def get_optimized_rf_params(Xtr, ytr, Xva, yva, feature_idx=None, budget=36):
    t13_path = ROOT / "results/tables/T13_hpo_best_models.json"
    if feature_idx is None and t13_path.exists():
        t13 = json.loads(t13_path.read_text(encoding="utf-8"))
        if "PSO" in t13 and "params" in t13["PSO"]:
            return t13["PSO"]["params"]
    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, _, _ = hpo.pso(obj, 6, budget, seed=SEED)
    return hpo.decode_rf(bx)


def _flatten_signed_shap(sv, classes, feature_names):
    """Preserve signed per-class SHAP values without using y_test (zero leakage)."""
    if isinstance(sv, list):
        # List of C arrays each (N, D) -> stack to (N, D, C)
        arr = np.stack(sv, axis=-1)
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        arr = sv
    else:
        arr = np.asarray(sv)[:, :, None]

    n_samples, n_feats, n_classes = arr.shape
    cols = [f"shap_{fn}_c{int(cls)}" for cls in classes[:n_classes] for fn in feature_names]
    # Transpose (N, D, C) -> (N, C, D) -> (N, C * D) to match [c0_f0..c0_fD, c1_f0..]
    flat = np.transpose(arr, (0, 2, 1)).reshape(n_samples, n_classes * n_feats)
    return pd.DataFrame(flat, columns=cols)


def generate_shap_datasets(feature_idx=None, n_sample=None):
    import shap

    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=feature_idx)
    opt_params = get_optimized_rf_params(s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], feature_idx=feature_idx)

    t0 = time.time()
    clf_s0 = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(s0["X_train"], s0["y_train"])
    exp_s0 = shap.TreeExplainer(clf_s0)
    print(f"Fitted S0 Optimized RF in {round(time.time() - t0, 2)}s | params={opt_params}")

    xai_dir = ROOT / "xai_datasets"
    xai_dir.mkdir(parents=True, exist_ok=True)
    scenarios = common.list_scenarios(ROOT)

    for sc_name in scenarios:
        sc = common.get_scenario(sc_name, ROOT, feature_idx=feature_idx)

        # S1_ (concept drift) and S3_ (emerging class) get their own scenario-trained model & explainer
        if sc_name.startswith("S1_") or sc_name == "S3_emerging":
            clf_sc = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(sc["X_train"], sc["y_train"])
            exp_sc = shap.TreeExplainer(clf_sc)
            classes_sc = clf_sc.classes_
        else:
            exp_sc = exp_s0
            classes_sc = clf_s0.classes_

        parts = ["train", "val", "test"]
        if sc_name == "S3_emerging":
            parts.extend(["adapt", "test_pure"])

        for part in parts:
            k_x = f"X_{part}"
            if k_x not in sc:
                continue
            X = sc[k_x]
            y = sc[f"y_{part}"]
            if n_sample is not None and len(X) > n_sample:
                idx = np.random.default_rng(SEED).choice(len(X), size=n_sample, replace=False)
                X, y = X[idx], y[idx]

            sv = exp_sc.shap_values(X)
            df = _flatten_signed_shap(sv, classes_sc, sc["feature_names"])
            df["target_label"] = y
            fname = f"{sc_name}_{part}_shap.csv"
            df.to_csv(xai_dir / fname, index=False)
            print(f"Saved {fname} (shape {df.shape})")


def _load_xy(csv_path):
    df = pd.read_csv(csv_path)
    return df.drop(columns=["target_label"]).values, df["target_label"].values


def _eval_s3_xai(xai_dir, opt_params):
    s3_tr = xai_dir / "S3_emerging_train_shap.csv"
    s3_va = xai_dir / "S3_emerging_val_shap.csv"
    s3_ad = xai_dir / "S3_emerging_adapt_shap.csv"
    if not (s3_tr.exists() and s3_va.exists()):
        return pd.DataFrame()

    Xtr, ytr = _load_xy(s3_tr)
    Xva, yva = _load_xy(s3_va)

    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, _, _ = hpo.pso(obj, 6, 36, seed=SEED)
    s3_opt_params = hpo.decode_rf(bx)

    rows = []
    for m_label, params in [("XAI-based retrained", {"n_estimators": 200}), ("XAI-based optimized", s3_opt_params)]:
        clf_closed = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
        val_max_p = clf_closed.predict_proba(Xva).max(axis=1)
        thresh = float(np.percentile(val_max_p, 5))

        for split_name in ["test_pure", "test"]:
            p = xai_dir / f"S3_emerging_{split_name}_shap.csv"
            if not p.exists():
                continue
            Xte, yte = _load_xy(p)
            probs = clf_closed.predict_proba(Xte)
            max_p = probs.max(axis=1)
            preds_closed = clf_closed.classes_[probs.argmax(axis=1)]
            is_unk = (yte == 5).astype(int)
            auroc = float(roc_auc_score(is_unk, 1.0 - max_p)) if len(np.unique(is_unk)) == 2 else float("nan")
            preds_unk = np.where(max_p < thresh, 5, preds_closed)
            known_mask = (yte != 5)
            known_fp = float((preds_unk[known_mask] == 5).mean()) if known_mask.any() else float("nan")

            sc_c, _ = common.evaluate_predictions(yte, preds_closed, rare_class=5)
            sc_u, _ = common.evaluate_predictions(yte, preds_unk, rare_class=5)
            rows.append({
                "model": m_label, "stage": "1_closed_set", "eval_split": split_name,
                "accuracy": round(sc_c["accuracy"], 4), "macro_f1": round(sc_c["macro_f1"], 4),
                "emerging_recall": round(sc_c["rare_recall"], 4), "unknown_auroc": round(auroc, 4),
                "known_fp_rate": 0.0, "best_params": json.dumps(params),
            })
            rows.append({
                "model": m_label, "stage": "2_unknown_detector", "eval_split": split_name,
                "accuracy": round(sc_u["accuracy"], 4), "macro_f1": round(sc_u["macro_f1"], 4),
                "emerging_recall": round(sc_u["rare_recall"], 4), "unknown_auroc": round(auroc, 4),
                "known_fp_rate": round(known_fp, 4), "best_params": json.dumps(params),
            })

        if s3_ad.exists():
            Xad, yad = _load_xy(s3_ad)
            clf_upd = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(
                np.vstack([Xtr, Xad]), np.concatenate([ytr, yad])
            )
            for split_name in ["test_pure", "test"]:
                p = xai_dir / f"S3_emerging_{split_name}_shap.csv"
                if not p.exists():
                    continue
                Xte, yte = _load_xy(p)
                sc_a, _ = common.evaluate_predictions(yte, clf_upd.predict(Xte), rare_class=5)
                rows.append({
                    "model": m_label, "stage": "3_adapt_updated", "eval_split": split_name,
                    "accuracy": round(sc_a["accuracy"], 4), "macro_f1": round(sc_a["macro_f1"], 4),
                    "emerging_recall": round(sc_a["rare_recall"], 4), "unknown_auroc": float("nan"),
                    "known_fp_rate": float("nan"), "best_params": json.dumps(params),
                })

    return pd.DataFrame(rows)


def _build_t22_full_table(xai_df, tab_dir):
    m5_path = tab_dir / "M5_unified_all_scenarios.csv"
    t13_path = tab_dir / "T13_hpo_best_models.json"
    if not m5_path.exists():
        return
    m5 = pd.read_csv(m5_path)
    opt_params_str = "{}"
    if t13_path.exists():
        t13 = json.loads(t13_path.read_text(encoding="utf-8"))
        opt_params_str = json.dumps(t13.get("PSO", {}).get("params", {}))

    base_map = {"Baseline (128)": ("Baseline", json.dumps({"n_estimators": 200})),
                "Optimized HPO (128)": ("Optimized", opt_params_str)}
    rows = []
    for _, r in m5[m5["model"].isin(base_map.keys())].iterrows():
        m_name, p_str = base_map[r["model"]]
        rows.append({
            "scenario": r["scenario"], "model": m_name,
            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "rare_recall": r["rare_recall"], "best_hyperparameters": p_str,
        })
    for _, r in xai_df.iterrows():
        rows.append({
            "scenario": r["scenario"], "model": r["model"],
            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "rare_recall": r["rare_recall"], "best_hyperparameters": r["best_params"],
        })
    pd.DataFrame(rows).to_csv(tab_dir / "T22_full_4models.csv", index=False)


def run_xai_pipeline(xai_dir=None):
    xai_dir = ROOT / "xai_datasets" if xai_dir is None else Path(xai_dir)
    tr_file = xai_dir / "S0_baseline_train_shap.csv"
    va_file = xai_dir / "S0_baseline_val_shap.csv"
    if not tr_file.exists():
        print(f"Notice: {tr_file} not found. Member 4 has not generated SHAP datasets yet.")
        print("To generate them, run: python src/models/xai_pipeline_tasks18_22.py --generate-shap")
        return

    Xtr, ytr = _load_xy(tr_file)
    Xva, yva = _load_xy(va_file)

    # Task 18: Retrain on SHAP features (Baseline RF-200)
    clf_ret = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    # Task 19: Tune classifier trained on SHAP dataset with PSO
    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, _, _ = hpo.pso(obj, 6, 36, seed=SEED)
    opt_params = hpo.decode_rf(bx)
    clf_opt = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    results, per_class_list = [], []
    tab_dir = ROOT / "results/tables"
    scenarios = common.list_scenarios(ROOT)

    for sc_name in scenarios:
        te_file = xai_dir / f"{sc_name}_test_shap.csv"
        if not te_file.exists():
            continue
        sc_meta = common.get_scenario(sc_name, ROOT)
        rare_cls = sc_meta["rare_class"]
        Xte, yte = _load_xy(te_file)

        # For S1_, evaluate both S0-trained (old_model) and S1-retrained if S1 train SHAP exists
        eval_pairs = []
        if sc_name.startswith("S1_"):
            for name, clf, params in [("XAI-based retrained", clf_ret, {"n_estimators": 200}),
                                      ("XAI-based optimized", clf_opt, opt_params)]:
                eval_pairs.append((f"{sc_name} (old_model)", name, clf, params))
            s1_tr = xai_dir / f"{sc_name}_train_shap.csv"
            if s1_tr.exists():
                X1tr, y1tr = _load_xy(s1_tr)
                c1_ret = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(X1tr, y1tr)
                c1_opt = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(X1tr, y1tr)
                eval_pairs.append((f"{sc_name} (retrained)", "XAI-based retrained", c1_ret, {"n_estimators": 200}))
                eval_pairs.append((f"{sc_name} (retrained)", "XAI-based optimized", c1_opt, opt_params))
        elif sc_name == "S3_emerging":
            # Handled in dedicated 2-stage S3 evaluator, plus closed-set summary from S3 train SHAP
            s3_tr = xai_dir / "S3_emerging_train_shap.csv"
            if s3_tr.exists():
                X3tr, y3tr = _load_xy(s3_tr)
                c3_ret = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(X3tr, y3tr)
                c3_opt = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(X3tr, y3tr)
                eval_pairs.append((sc_name, "XAI-based retrained", c3_ret, {"n_estimators": 200}))
                eval_pairs.append((sc_name, "XAI-based optimized", c3_opt, opt_params))
        else:
            for name, clf, params in [("XAI-based retrained", clf_ret, {"n_estimators": 200}),
                                      ("XAI-based optimized", clf_opt, opt_params)]:
                eval_pairs.append((sc_name, name, clf, params))

        for scen_label, m_name, clf, params in eval_pairs:
            preds = clf.predict(Xte)
            summ, pc = common.evaluate_predictions(yte, preds, rare_class=rare_cls)
            results.append({
                "scenario": scen_label, "model": m_name,
                "accuracy": round(summ["accuracy"], 4), "macro_f1": round(summ["macro_f1"], 4),
                "rare_recall": round(summ.get("rare_recall", float("nan")), 4),
                "n_rare": summ.get("n_rare", 0), "best_params": json.dumps(params),
            })
            pc["scenario"] = scen_label
            pc["model"] = m_name
            per_class_list.append(pc)

    res_df = pd.DataFrame(results)
    res_df.to_csv(tab_dir / "T22_xai_models_evaluation.csv", index=False)
    if per_class_list:
        pd.concat(per_class_list, ignore_index=True).to_csv(tab_dir / "T22_xai_per_class.csv", index=False)

    s3_df = _eval_s3_xai(xai_dir, opt_params)
    if not s3_df.empty:
        s3_df.to_csv(tab_dir / "T22_xai_S3_emerging.csv", index=False)

    _build_t22_full_table(res_df, tab_dir)
    print(f"Saved XAI evaluation tables to {tab_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-shap", action="store_true", help="Generate SHAP datasets via TreeExplainer")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample limit per split for speed")
    args = parser.parse_args()

    if args.generate_shap:
        generate_shap_datasets(feature_idx=common.load_selected_features(ROOT), n_sample=args.sample)
    run_xai_pipeline()
