import json
import time
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402

SEED = 42


def tune_on_selected(Xtr, ytr, Xva, yva, budget=36):
    obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=SEED)
    bx, bf, _ = hpo.pso(obj, 6, budget, seed=SEED)
    return hpo.decode_rf(bx), float(1.0 - bf)


def eval_s3_emerging(feature_idx, model_label, rf_params):
    s3 = common.get_scenario("S3_emerging", ROOT, feature_idx=feature_idx)
    Xtr, ytr = s3["X_train"], s3["y_train"]
    Xva, yva = s3["X_val"], s3["y_val"]
    Xad, yad = s3["X_adapt"], s3["y_adapt"]
    rows = []

    # Stage 1: Closed-set model (trained only on classes 0..4)
    clf_closed = RandomForestClassifier(**rf_params, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    # Calibrate unknown threshold on val (5th percentile of max predicted prob)
    val_max_p = clf_closed.predict_proba(Xva).max(axis=1)
    thresh = float(np.percentile(val_max_p, 5))

    for split_name in ["test_pure", "test"]:
        Xte, yte = s3[f"X_{split_name}"], s3[f"y_{split_name}"]
        probs = clf_closed.predict_proba(Xte)
        max_p = probs.max(axis=1)
        preds_closed = clf_closed.classes_[probs.argmax(axis=1)]

        # Unknown detection: score = 1 - max_p, true unknown = (y == 5)
        is_unk = (yte == 5).astype(int)
        auroc = float(roc_auc_score(is_unk, 1.0 - max_p)) if len(np.unique(is_unk)) == 2 else float("nan")
        preds_unk = np.where(max_p < thresh, 5, preds_closed)

        sum_c, _ = common.evaluate_predictions(yte, preds_closed, rare_class=5)
        sum_u, _ = common.evaluate_predictions(yte, preds_unk, rare_class=5)
        rows.append({
            "model": model_label, "stage": "1_closed_set", "eval_split": split_name,
            "accuracy": round(sum_c["accuracy"], 4), "macro_f1": round(sum_c["macro_f1"], 4),
            "emerging_recall": round(sum_c["rare_recall"], 4), "unknown_auroc": round(auroc, 4),
            "threshold": round(thresh, 4),
        })
        rows.append({
            "model": model_label, "stage": "2_unknown_detector", "eval_split": split_name,
            "accuracy": round(sum_u["accuracy"], 4), "macro_f1": round(sum_u["macro_f1"], 4),
            "emerging_recall": round(sum_u["rare_recall"], 4), "unknown_auroc": round(auroc, 4),
            "threshold": round(thresh, 4),
        })

    # Stage 3: Pure emerging-class adaptation (train + adapt_newclass, isolates new class from drift)
    if "X_adapt_newclass" in s3:
        X_nc = np.vstack([Xtr, s3["X_adapt_newclass"]])
        y_nc = np.concatenate([ytr, s3["y_adapt_newclass"]])
        clf_nc = RandomForestClassifier(**rf_params, random_state=SEED, n_jobs=-1).fit(X_nc, y_nc)
        for split_name in ["test_pure", "test"]:
            Xte, yte = s3[f"X_{split_name}"], s3[f"y_{split_name}"]
            sum_nc, _ = common.evaluate_predictions(yte, clf_nc.predict(Xte), rare_class=5)
            rows.append({
                "model": model_label, "stage": "3_adapt_newclass_only", "eval_split": split_name,
                "accuracy": round(sum_nc["accuracy"], 4), "macro_f1": round(sum_nc["macro_f1"], 4),
                "emerging_recall": round(sum_nc["rare_recall"], 4), "unknown_auroc": float("nan"),
                "threshold": float("nan"),
            })

    # Stage 4: Full adapt-updated model (train + adapt batches 4-6, includes Toluene + drift)
    X_upd = np.vstack([Xtr, Xad])
    y_upd = np.concatenate([ytr, yad])
    clf_upd = RandomForestClassifier(**rf_params, random_state=SEED, n_jobs=-1).fit(X_upd, y_upd)

    for split_name in ["test_pure", "test"]:
        Xte, yte = s3[f"X_{split_name}"], s3[f"y_{split_name}"]
        preds_upd = clf_upd.predict(Xte)
        sum_a, _ = common.evaluate_predictions(yte, preds_upd, rare_class=5)
        rows.append({
            "model": model_label, "stage": "4_adapt_full", "eval_split": split_name,
            "accuracy": round(sum_a["accuracy"], 4), "macro_f1": round(sum_a["macro_f1"], 4),
            "emerging_recall": round(sum_a["rare_recall"], 4), "unknown_auroc": float("nan"),
            "threshold": float("nan"),
        })
    return rows


def main():
    tab_dir = ROOT / "results/tables"
    fig_dir = ROOT / "results/figures"
    sel_idx = common.load_selected_features(ROOT)
    assert sel_idx is not None, "Run ga_feature_selection.py first!"

    t13_best = json.loads((tab_dir / "T13_hpo_best_models.json").read_text(encoding="utf-8"))
    best_all128_params = t13_best["PSO"]["params"]

    s0_sel = common.get_scenario("S0_baseline", ROOT, feature_idx=sel_idx)
    best_sel_params, sel_val_f1 = tune_on_selected(
        s0_sel["X_train"], s0_sel["y_train"], s0_sel["X_val"], s0_sel["y_val"], budget=36
    )
    print(f"GA-FS (17 feats) + PSO-HPO val macro-F1 = {sel_val_f1:.4f} | params = {best_sel_params}")

    model_configs = [
        ("Baseline (128)", None, {"n_estimators": 200}),
        ("Optimized HPO (128)", None, best_all128_params),
        ("GA-FS Baseline (17)", sel_idx, {"n_estimators": 200}),
        ("GA-FS + Optimized (17)", sel_idx, best_sel_params),
    ]

    # 1) S3 Emerging Class 2-stage + adapt evaluation
    s3_rows = []
    for label, fidx, params in model_configs:
        s3_rows.extend(eval_s3_emerging(fidx, label, params))
    s3_df = pd.DataFrame(s3_rows)
    s3_df.to_csv(tab_dir / "M5_S3_emerging_evaluation.csv", index=False)

    # 2) Unified Evaluation across all scenarios
    scenarios = common.list_scenarios(ROOT)
    unified_rows = []
    per_class_rows = []

    # Pre-train S0 models for evaluating S1 "old model" (un-retrained)
    s0_full = common.get_scenario("S0_baseline", ROOT, feature_idx=None)
    old_models = {}
    for label, fidx, params in model_configs:
        Xtr0 = s0_full["X_train"] if fidx is None else s0_full["X_train"][:, fidx]
        t0 = time.time()
        clf0 = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(Xtr0, s0_full["y_train"])
        old_models[label] = (clf0, round(time.time() - t0, 3))

    for sc_name in scenarios:
        for label, fidx, params in model_configs:
            sc = common.get_scenario(sc_name, ROOT, feature_idx=fidx)
            if sc_name.startswith("S1_"):
                # Evaluate BOTH old model and retrained model on S1
                clf_old, fit_s_old = old_models[label]
                preds_old = clf_old.predict(sc["X_test"])
                sum_o, pc_o = common.evaluate_predictions(sc["y_test"], preds_old, sc["rare_class"])
                unified_rows.append({
                    "scenario": f"{sc_name} (old_model)", "model": label,
                    "accuracy": round(sum_o["accuracy"], 4), "macro_precision": round(sum_o["macro_precision"], 4),
                    "macro_recall": round(sum_o["macro_recall"], 4), "macro_f1": round(sum_o["macro_f1"], 4),
                    "rare_recall": round(sum_o.get("rare_recall", float("nan")), 4), "fit_seconds": fit_s_old,
                })
                pc_o["scenario"] = f"{sc_name} (old_model)"
                pc_o["model"] = label
                per_class_rows.append(pc_o)

                t0 = time.time()
                clf_ret = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(sc["X_train"], sc["y_train"])
                fit_s_ret = round(time.time() - t0, 3)
                preds_ret = clf_ret.predict(sc["X_test"])
                sum_r, pc_r = common.evaluate_predictions(sc["y_test"], preds_ret, sc["rare_class"])
                unified_rows.append({
                    "scenario": f"{sc_name} (retrained)", "model": label,
                    "accuracy": round(sum_r["accuracy"], 4), "macro_precision": round(sum_r["macro_precision"], 4),
                    "macro_recall": round(sum_r["macro_recall"], 4), "macro_f1": round(sum_r["macro_f1"], 4),
                    "rare_recall": round(sum_r.get("rare_recall", float("nan")), 4), "fit_seconds": fit_s_ret,
                })
                pc_r["scenario"] = f"{sc_name} (retrained)"
                pc_r["model"] = label
                per_class_rows.append(pc_r)
            else:
                t0 = time.time()
                clf = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1).fit(sc["X_train"], sc["y_train"])
                fit_s = round(time.time() - t0, 3)
                preds = clf.predict(sc["X_test"])
                summ, pc = common.evaluate_predictions(sc["y_test"], preds, sc["rare_class"])
                unified_rows.append({
                    "scenario": sc_name, "model": label,
                    "accuracy": round(summ["accuracy"], 4), "macro_precision": round(summ["macro_precision"], 4),
                    "macro_recall": round(summ["macro_recall"], 4), "macro_f1": round(summ["macro_f1"], 4),
                    "rare_recall": round(summ.get("rare_recall", float("nan")), 4), "fit_seconds": fit_s,
                })
                pc["scenario"] = sc_name
                pc["model"] = label
                per_class_rows.append(pc)

    uni_df = pd.DataFrame(unified_rows)
    pc_df = pd.concat(per_class_rows, ignore_index=True)
    uni_df.to_csv(tab_dir / "M5_unified_all_scenarios.csv", index=False)
    pc_df.to_csv(tab_dir / "M5_per_class_precision_recall.csv", index=False)

    # Plot key scenarios comparison
    key_scs = ["S0_baseline", "S2_px", "S4_py", "S3_emerging", "S1_region_30 (old_model)", "S1_region_30 (retrained)"]
    sub = uni_df[uni_df["scenario"].isin(key_scs)]
    piv = sub.pivot(index="scenario", columns="model", values="macro_f1").loc[key_scs]
    ax = piv.plot(kind="bar", figsize=(13, 5), rot=20)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("M5 Unified Evaluation: Macro-F1 Across Scenarios (All 128 vs GA-FS 17)")
    ax.legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_M5_scenario_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n=== S3 Emerging Summary (test split) ===")
    print(s3_df[s3_df["eval_split"] == "test"].to_string(index=False))
    print("\n=== Key Scenarios Macro-F1 ===")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
