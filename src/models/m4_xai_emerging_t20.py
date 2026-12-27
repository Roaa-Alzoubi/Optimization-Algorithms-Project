"""
Member 4 - Task 20: the XAI-based classifier on the emerging-class scenario (S3).

  (i)  Unknown detection: a record is flagged "unknown" when the classifier's
       highest class probability is below a threshold. The threshold is set on
       VALIDATION data (known classes only) so that about 5% of known records
       are flagged. Test labels are never used to choose it.
  (ii) Update with labeled examples: a fraction of the new-class test records
       is labeled and added to training, the explainer and the XAI classifier
       are retrained, and the remaining test records are evaluated.

Both parts are run for the XAI classifier (signed SHAP features) and, for
comparison, for the same Random Forest on the original features.

Reuses the functions of m4_signed_shap_t14.py (same explainer, same SHAP).

Outputs:
  results/tables/T20_unknown_detection.csv
  results/tables/T20_update_with_new_class.csv

Usage (from project root):
  python src/models/m4_xai_emerging_t20.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from m4_signed_shap_t14 import (SEED, TAB_DIR, ga_feature_idx, gas_name,  # noqa: E402
                                load_params, oof_shap, rf, shap_both)

SCENARIO = "S3_emerging"
FALSE_UNKNOWN_RATE = 0.05     # target share of known validation records flagged
ADD_FRACTIONS = [0.05, 0.10, 0.20]
UNKNOWN = -1


def fit_xai(params, Xtr, ytr):
    """Explainer on raw features + XAI classifier on out-of-fold signed SHAP."""
    explainer = rf(params).fit(Xtr, ytr)
    s_tr, _, _ = oof_shap(params, Xtr, ytr)
    xai_clf = rf({"n_estimators": 200}).fit(s_tr, ytr)
    return explainer, xai_clf


def detection_row(name, conf_val, conf_te, pred_te, y_te, new):
    tau = float(np.quantile(conf_val, FALSE_UNKNOWN_RATE))
    flag = conf_te < tau
    is_new = np.isin(y_te, new)
    open_pred = np.where(flag, UNKNOWN, pred_te)
    open_true = np.where(is_new, UNKNOWN, y_te)
    return {
        "model": name,
        "threshold": round(tau, 4),
        "auroc_new_vs_known": round(roc_auc_score(is_new, -conf_te), 4),
        "new_class_flagged_unknown": round(flag[is_new].mean(), 4),
        "known_flagged_unknown": round(flag[~is_new].mean(), 4),
        "known_accuracy_not_flagged": round(
            (pred_te[~is_new & ~flag] == y_te[~is_new & ~flag]).mean(), 4),
        "open_set_macro_f1": round(
            f1_score(open_true, open_pred, average="macro", zero_division=0), 4),
    }


def main():
    params, tag = load_params()
    idx = ga_feature_idx()
    sc = common.get_scenario(SCENARIO, ROOT, feature_idx=idx)
    Xtr, ytr = np.asarray(sc["X_train"]), np.asarray(sc["y_train"])
    Xva, yva = np.asarray(sc["X_val"]), np.asarray(sc["y_val"])
    Xte, yte = np.asarray(sc["X_test"]), np.asarray(sc["y_test"])
    offset = int(min(ytr.min(), yte.min()))
    new = sorted(set(np.unique(yte)) - set(np.unique(ytr)))
    if not new:
        raise SystemExit(f"{SCENARIO}: no unseen class in the test split.")
    if np.isin(yva, new).any():
        raise SystemExit("Validation split contains the new class: threshold "
                         "would use information about it.")
    new_names = [gas_name(c, offset) for c in new]
    print(f"{SCENARIO}: new class {new_names}, "
          f"{np.isin(yte, new).sum()} of {len(yte)} test records")

    # (i) Unknown detection
    explainer, xai_clf = fit_xai(params, Xtr, ytr)
    s_va, _, _ = shap_both(explainer, Xva)
    s_te, _, _ = shap_both(explainer, Xte)
    rows = [
        detection_row("XAI classifier (signed SHAP)",
                      xai_clf.predict_proba(s_va).max(1),
                      xai_clf.predict_proba(s_te).max(1),
                      xai_clf.predict(s_te), yte, new),
        detection_row("Random Forest (original features)",
                      explainer.predict_proba(Xva).max(1),
                      explainer.predict_proba(Xte).max(1),
                      explainer.predict(Xte), yte, new),
    ]
    det = pd.DataFrame(rows)
    det.to_csv(TAB_DIR / "T20_unknown_detection.csv", index=False)
    print("\n(i) Unknown detection")
    print(det.to_string(index=False))

    # (ii) Update with labeled examples of the new class
    rng = np.random.default_rng(SEED)
    new_idx = np.flatnonzero(np.isin(yte, new))
    upd = []
    for frac in [0.0] + ADD_FRACTIONS:
        add = rng.permutation(new_idx)[:int(round(frac * len(new_idx)))]
        keep = np.setdiff1d(np.arange(len(yte)), add)
        Xa, ya = np.vstack([Xtr, Xte[add]]), np.concatenate([ytr, yte[add]])
        X_eval, y_eval = Xte[keep], yte[keep]

        ex, clf = fit_xai(params, Xa, ya)
        s_eval, _, _ = shap_both(ex, X_eval)
        for name, pred in [("XAI classifier (signed SHAP)", clf.predict(s_eval)),
                           ("Random Forest (original features)", ex.predict(X_eval))]:
            upd.append({
                "model": name,
                "added_fraction": frac,
                "added_records": len(add),
                "macro_f1": round(f1_score(y_eval, pred, average="macro",
                                           zero_division=0), 4),
                "new_class_recall": round(recall_score(
                    np.isin(y_eval, new), np.isin(pred, new), zero_division=0), 4),
            })
        print(f"(ii) added {frac:.0%} ({len(add)} records) done")

    upd = pd.DataFrame(upd)
    upd.to_csv(TAB_DIR / "T20_update_with_new_class.csv", index=False)
    print("\n(ii) Update with labeled new-class examples")
    print(upd.to_string(index=False))
    print(f"\nSaved {TAB_DIR / 'T20_unknown_detection.csv'}")
    print(f"Saved {TAB_DIR / 'T20_update_with_new_class.csv'}")


if __name__ == "__main__":
    main()
