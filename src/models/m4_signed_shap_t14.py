"""
Member 4 - T14/T16 improvements (adds to xai_pipeline_tasks18_22.py, does not replace it).

What this script adds that the existing pipeline does not have:
  1. SHAP from the OPTIMIZED classifier (T14), read from
     results/tables/T13_hpo_best_models.json.
  2. SIGNED SHAP values for the predicted class (direction kept), plus
     record_id and predicted_label columns (T16).
  3. Ablation: XAI-retrained classifier on signed vs. absolute SHAP,
     per scenario, with the same explainer model.
  4. Leakage check for the emerging-class scenario.

Outputs (the team's files in xai_datasets/ are NOT overwritten):
  xai_datasets/signed_<model>/<scenario>_<part>_shap_signed.csv
  results/tables/T14_signed_vs_abs_shap_<model>.csv   (<model> = GA/PSO/SA/rf200)

Usage (from project root):
  python src/models/m4_signed_shap_t14.py              (best HPO model)
  python src/models/m4_signed_shap_t14.py --algo GA    (a specific one)
  python src/models/m4_signed_shap_t14.py --baseline   (team's RF-200)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

SEED = 42
XAI_DIR = ROOT / "xai_datasets"
TAB_DIR = ROOT / "results" / "tables"
HPO_FILE = TAB_DIR / "T13_hpo_best_models.json"


def ga_feature_idx():
    """Recover the GA-selected features from the team's existing SHAP table."""
    header = pd.read_csv(XAI_DIR / "S0_baseline_train_shap.csv", nrows=0).columns
    names = [c[len("shap_"):] for c in header if c.startswith("shap_")]
    all_names = list(common.get_scenario("S0_baseline", ROOT)["feature_names"])
    return [all_names.index(n) for n in names]


def load_params(algo="best", baseline=False):
    """Optimized RF hyperparameters from T13 (chosen by VALIDATION F1, never test)."""
    if baseline or not HPO_FILE.exists():
        if not baseline:
            print(f"NOTE: {HPO_FILE} not found -> using RF-200")
        return {"n_estimators": 200}, "rf200"
    hpo = json.loads(HPO_FILE.read_text())
    if algo == "best":
        algo = max(hpo, key=lambda a: hpo[a]["val_macro_f1"])
    print(f"Explainer model = {algo}-optimized RF "
          f"(val macro-F1 {hpo[algo]['val_macro_f1']})")
    return hpo[algo]["params"], algo


def to_3d(sv, n_classes):
    """Return SHAP values as (N, D, C) whatever the shap version gives."""
    if isinstance(sv, list):
        return np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:  # binary case with a single output
        return np.stack([-sv, sv], axis=-1) if n_classes == 2 else sv[..., None]
    return sv


def xai_score(Xtr, ytr, Xte, yte):
    clf = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return (round(accuracy_score(yte, pred), 4),
            round(f1_score(yte, pred, average="macro", zero_division=0), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="best", choices=["best", "GA", "PSO", "SA"],
                    help="Which T13 HPO result to use (best = highest val F1)")
    ap.add_argument("--baseline", action="store_true",
                    help="Use the team's fixed RF-200 instead of the HPO model")
    args = ap.parse_args()
    params, tag = load_params(args.algo, args.baseline)
    out_dir = XAI_DIR / f"signed_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    feature_idx = ga_feature_idx()
    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=feature_idx)
    names = list(s0["feature_names"])
    print(f"Using {len(names)} GA-selected features and params {params}")

    t0 = time.time()
    model = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1)
    model.fit(s0["X_train"], s0["y_train"])
    print(f"Fitted explainer model in {time.time() - t0:.1f}s")
    classes = model.classes_
    explainer = shap.TreeExplainer(model)

    rows = []
    for sc_name in common.list_scenarios(ROOT):
        sc = common.get_scenario(sc_name, ROOT, feature_idx=feature_idx)

        # Leakage check: the explainer model must not have seen the new class
        if "emerging" in sc_name.lower():
            unseen = set(np.unique(sc["y_test"])) - set(np.unique(sc["y_train"]))
            leaked = unseen & set(classes)
            if leaked:
                print(f"WARNING [{sc_name}]: explainer model was trained on "
                      f"class(es) {sorted(leaked)} that this scenario treats as "
                      "unseen -> SHAP features leak information about them.")

        tables = {}
        for part in ["train", "val", "test"]:
            if f"X_{part}" not in sc:
                continue
            X, y = sc[f"X_{part}"], sc[f"y_{part}"]
            sv = to_3d(explainer.shap_values(X), len(classes))
            pred = model.predict(X)
            ci = np.searchsorted(classes, pred)
            signed = sv[np.arange(len(X)), :, ci]        # predicted class, signed
            absmean = np.abs(sv).mean(axis=-1)           # team's current method

            df = pd.DataFrame(signed, columns=[f"shap_{n}" for n in names])
            df.insert(0, "record_id", np.arange(len(X)))
            df["predicted_label"] = pred
            df["target_label"] = y
            df.to_csv(out_dir / f"{sc_name}_{part}_shap_signed.csv", index=False)
            tables[part] = (signed, absmean, y)

        if "train" in tables and "test" in tables:
            s_tr, a_tr, y_tr = tables["train"]
            s_te, a_te, y_te = tables["test"]
            abs_acc, abs_f1 = xai_score(a_tr, y_tr, a_te, y_te)
            sgn_acc, sgn_f1 = xai_score(s_tr, y_tr, s_te, y_te)
            rows.append({"scenario": sc_name,
                         "abs_accuracy": abs_acc, "abs_macro_f1": abs_f1,
                         "signed_accuracy": sgn_acc, "signed_macro_f1": sgn_f1,
                         "f1_gain": round(sgn_f1 - abs_f1, 4)})
            print(f"{sc_name:15s} abs F1={abs_f1:.4f}  signed F1={sgn_f1:.4f}")

    res = pd.DataFrame(rows)
    res.insert(1, "explainer_model", tag)
    res.to_csv(TAB_DIR / f"T14_signed_vs_abs_shap_{tag}.csv", index=False)
    print(f"\nSaved signed SHAP tables to {out_dir}")
    print(f"Saved comparison to {TAB_DIR / f'T14_signed_vs_abs_shap_{tag}.csv'}")


if __name__ == "__main__":
    main()