import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402

SEED = 42
DROP_META_COLS = ["target_label", "record_id", "predicted_label"]


def get_optimized_rf_params(Xtr, ytr, Xva, yva, feature_idx=None, budget=36):
    t13_path = ROOT / "results/tables/T13_hpo_best_models.json"
    if feature_idx is None and t13_path.exists():
        t13 = json.loads(t13_path.read_text(encoding="utf-8"))
        if "PSO" in t13 and "params" in t13["PSO"]:
            return t13["PSO"]["params"]
    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, _, _ = hpo.pso(obj, 6, budget, seed=SEED)
    return hpo.decode_rf(bx)


def _signed_shap_for_predicted_class(sv, clf, X, feature_names):
    """Extract signed SHAP values for the model's own predicted class (zero y_test leakage)."""
    preds = clf.predict(X)
    class_to_idx = {int(c): i for i, c in enumerate(clf.classes_)}
    pred_idx = np.array([class_to_idx[int(p)] for p in preds])

    if isinstance(sv, list):
        arr = np.stack(sv, axis=-1)  # (N, D, C)
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        arr = sv
    else:
        arr = np.asarray(sv)[:, :, None]

    out = arr[np.arange(len(X)), :, pred_idx]  # (N, D)
    cols = [f"shap_{fn}" for fn in feature_names]
    return pd.DataFrame(out, columns=cols)


def generate_shap_datasets(feature_idx=None, n_sample=None, clean_s1_s3_only=False):
    import shap

    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=feature_idx)
    opt_params = get_optimized_rf_params(
        s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], feature_idx=feature_idx
    )

    t0 = time.time()
    clf_s0 = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(s0["X_train"], s0["y_train"])
    exp_s0 = shap.TreeExplainer(clf_s0)
    print(f"Fitted S0 Optimized RF in {round(time.time() - t0, 2)}s | params={opt_params}")

    out_dir = ROOT / "xai_datasets/m5_clean_shap" if clean_s1_s3_only else ROOT / "xai_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = common.list_scenarios(ROOT)

    # Baseline S0 mean |SHAP| on test for Concept Drift Spearman comparison
    sv_s0_test = exp_s0.shap_values(s0["X_test"])
    s0_df_test = _signed_shap_for_predicted_class(sv_s0_test, clf_s0, s0["X_test"], s0["feature_names"])
    s0_imp = s0_df_test.abs().mean(axis=0).values
    s0_top5 = set(s0_df_test.abs().mean(axis=0).nlargest(5).index)
    drift_rows = []

    for sc_name in scenarios:
        if clean_s1_s3_only and not (sc_name.startswith("S1_") or sc_name in ("S0_baseline", "S2_px", "S3_emerging", "S4_py")):
            continue

        sc = common.get_scenario(sc_name, ROOT, feature_idx=feature_idx)
        if sc_name.startswith("S1_") or sc_name == "S3_emerging":
            clf_sc = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(sc["X_train"], sc["y_train"])
            exp_sc = shap.TreeExplainer(clf_sc)
        else:
            clf_sc = clf_s0
            exp_sc = exp_s0

        parts = ["train", "val", "test"]
        if sc_name == "S3_emerging":
            parts.extend(["adapt", "adapt_newclass", "test_pure"])

        for part in parts:
            k_x = f"X_{part}"
            if k_x not in sc:
                continue
            X, y = sc[k_x], sc[f"y_{part}"]
            if n_sample is not None and len(X) > n_sample:
                idx = np.random.default_rng(SEED).choice(len(X), size=n_sample, replace=False)
                X, y = X[idx], y[idx]

            sv = exp_sc.shap_values(X)
            df = _signed_shap_for_predicted_class(sv, clf_sc, X, sc["feature_names"])
            df["target_label"] = y
            fname = f"{sc_name}_{part}_shap.csv"
            df.to_csv(out_dir / fname, index=False)

            if sc_name.startswith("S1_") and part == "test":
                sc_imp = df.drop(columns=["target_label"]).abs().mean(axis=0).values
                rho, pval = spearmanr(s0_imp, sc_imp)
                sc_top5 = set(df.drop(columns=["target_label"]).abs().mean(axis=0).nlargest(5).index)
                drift_rows.append({
                    "scenario": sc_name,
                    "spearman_rho_vs_S0": round(float(rho), 4),
                    "p_value": round(float(pval), 6),
                    "top5_overlap_count": len(s0_top5 & sc_top5),
                    "s1_top1_feature": df.drop(columns=["target_label"]).abs().mean(axis=0).idxmax(),
                })
        print(f"Generated SHAP for {sc_name}")

    if drift_rows:
        tab_dir = ROOT / "results/tables"
        pd.DataFrame(drift_rows).to_csv(tab_dir / "M5_S1_concept_drift_shap.csv", index=False)
        print("Saved M5_S1_concept_drift_shap.csv")


def _load_xy(csv_path):
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in DROP_META_COLS if c in df.columns]
    X = df.drop(columns=drop_cols).values
    y = df["target_label"].values
    return X, y


def _resolve_shap_path(sc_name, part, xai_dir):
    clean_dir = xai_dir / "m5_clean_shap"
    signed_pso = xai_dir / "signed_PSO"
    candidates = [
        clean_dir / f"{sc_name}_{part}_shap.csv",
        signed_pso / f"{sc_name}_{part}_shap_signed.csv",
        xai_dir / f"{sc_name}_{part}_shap.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _eval_s3_xai(xai_dir):
    s3_tr = _resolve_shap_path("S3_emerging", "train", xai_dir)
    s3_va = _resolve_shap_path("S3_emerging", "val", xai_dir)
    s3_ad = _resolve_shap_path("S3_emerging", "adapt", xai_dir)
    if s3_tr is None or s3_va is None:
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
            p = _resolve_shap_path("S3_emerging", split_name, xai_dir)
            if p is None:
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

        s3_nc = _resolve_shap_path("S3_emerging", "adapt_newclass", xai_dir)
        if s3_nc is not None:
            Xnc, ync = _load_xy(s3_nc)
            clf_nc = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(
                np.vstack([Xtr, Xnc]), np.concatenate([ytr, ync])
            )
            for split_name in ["test_pure", "test"]:
                p = _resolve_shap_path("S3_emerging", split_name, xai_dir)
                if p is None:
                    continue
                Xte, yte = _load_xy(p)
                sc_nc, _ = common.evaluate_predictions(yte, clf_nc.predict(Xte), rare_class=5)
                rows.append({
                    "model": m_label, "stage": "3_adapt_newclass_only", "eval_split": split_name,
                    "accuracy": round(sc_nc["accuracy"], 4), "macro_f1": round(sc_nc["macro_f1"], 4),
                    "emerging_recall": round(sc_nc["rare_recall"], 4), "unknown_auroc": float("nan"),
                    "known_fp_rate": float("nan"), "best_params": json.dumps(params),
                })

        if s3_ad is not None:
            Xad, yad = _load_xy(s3_ad)
            clf_upd = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(
                np.vstack([Xtr, Xad]), np.concatenate([ytr, yad])
            )
            for split_name in ["test_pure", "test"]:
                p = _resolve_shap_path("S3_emerging", split_name, xai_dir)
                if p is None:
                    continue
                Xte, yte = _load_xy(p)
                sc_a, _ = common.evaluate_predictions(yte, clf_upd.predict(Xte), rare_class=5)
                rows.append({
                    "model": m_label, "stage": "4_adapt_full", "eval_split": split_name,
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
    tr_file = _resolve_shap_path("S0_baseline", "train", xai_dir)
    va_file = _resolve_shap_path("S0_baseline", "val", xai_dir)
    if tr_file is None or va_file is None:
        print(f"Notice: S0_baseline SHAP datasets not found in {xai_dir}.")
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
        te_file = _resolve_shap_path(sc_name, "test", xai_dir)
        if te_file is None:
            continue
        sc_meta = common.get_scenario(sc_name, ROOT)
        rare_cls = sc_meta["rare_class"]
        Xte, yte = _load_xy(te_file)

        eval_pairs = []
        if sc_name.startswith("S1_"):
            for name, clf, params in [("XAI-based retrained", clf_ret, {"n_estimators": 200}),
                                      ("XAI-based optimized", clf_opt, opt_params)]:
                eval_pairs.append((f"{sc_name} (old_model)", name, clf, params))
            s1_tr = _resolve_shap_path(sc_name, "train", xai_dir)
            if s1_tr is not None:
                X1tr, y1tr = _load_xy(s1_tr)
                c1_ret = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(X1tr, y1tr)
                c1_opt = RandomForestClassifier(**opt_params, random_state=SEED, n_jobs=-1).fit(X1tr, y1tr)
                eval_pairs.append((f"{sc_name} (retrained)", "XAI-based retrained", c1_ret, {"n_estimators": 200}))
                eval_pairs.append((f"{sc_name} (retrained)", "XAI-based optimized", c1_opt, opt_params))
        elif sc_name == "S3_emerging":
            s3_tr = _resolve_shap_path("S3_emerging", "train", xai_dir)
            if s3_tr is not None:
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
                "accuracy": round(summ["accuracy"], 4),
                "macro_precision": round(summ["macro_precision"], 4),
                "macro_recall": round(summ["macro_recall"], 4),
                "macro_f1": round(summ["macro_f1"], 4),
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

    s3_df = _eval_s3_xai(xai_dir)
    if not s3_df.empty:
        s3_df.to_csv(tab_dir / "T22_xai_S3_emerging.csv", index=False)

    _build_t22_full_table(res_df, tab_dir)
    print(f"Saved XAI evaluation tables to {tab_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-shap", action="store_true", help="Generate SHAP datasets via TreeExplainer")
    parser.add_argument("--clean-s1-s3", action="store_true", help="Generate leak-free S1 and S3 SHAP into m5_clean_shap/")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample limit per split for speed")
    args = parser.parse_args()

    if args.generate_shap or args.clean_s1_s3:
        generate_shap_datasets(
            feature_idx=common.load_selected_features(ROOT),
            n_sample=args.sample,
            clean_s1_s3_only=args.clean_s1_s3,
        )
    run_xai_pipeline()
