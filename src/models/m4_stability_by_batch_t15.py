"""
Member 4 - T15: stability of feature importance for EACH future batch.
This is the direct test of the project hypothesis ("the most influential
features stay stable when the data change over time").

One explainer (PSO-optimized RF from T13, 17 GA features) is trained on the
historical training data (S0). Mean |SHAP| per feature is computed on the S0
test records (reference) and on the records of every later batch (from the
P(X)-shift scenario S2). Each batch ranking is compared with S0 using
Spearman's rho and the top-5 overlap. Macro-F1 per batch is added to show how
performance changes alongside the explanations.

Outputs:
  results/tables/T15_stability_by_batch.csv
  results/figures/T15_stability_by_batch.png

Usage (from project root):
  python src/models/m4_stability_by_batch_t15.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from m4_signed_shap_t14 import TAB_DIR, ga_feature_idx, load_params, rf, shap_both  # noqa: E402

FIG_DIR = ROOT / "results" / "figures"
SHIFT_SCENARIO = "S2_px"
TOP_K = 5


def find_batches(sc, part="test"):
    """Batch number of every record of a split, if the scenario provides it."""
    for key in [f"batch_{part}", f"b_{part}", f"{part}_batch", f"batches_{part}",
                f"{part}_batches"]:
        if key in sc:
            return np.asarray(sc[key])
    meta = sc.get(f"meta_{part}")
    if isinstance(meta, pd.DataFrame) and "batch" in meta:
        return meta["batch"].to_numpy()
    raise SystemExit(
        f"Could not find the batch of each {part} record in {SHIFT_SCENARIO}.\n"
        f"Keys returned by common.get_scenario: {sorted(sc.keys())}\n"
        "Send these keys to Claude so the script can be adapted.")


def importance(model, X):
    signed, _, _ = shap_both(model, X)
    return np.abs(signed).mean(axis=0)


def main():
    params, tag = load_params()
    idx = ga_feature_idx()
    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=idx)
    shift = common.get_scenario(SHIFT_SCENARIO, ROOT, feature_idx=idx)
    names = list(s0["feature_names"])
    batches = find_batches(shift)

    model = rf(params).fit(np.asarray(s0["X_train"]), np.asarray(s0["y_train"]))
    X0, y0 = np.asarray(s0["X_test"]), np.asarray(s0["y_test"])
    ref = importance(model, X0)
    ref_top = set(np.argsort(-ref)[:TOP_K])
    rows = [{"batch": "S0 test (old)", "n_records": len(X0), "spearman_rho": 1.0,
             f"top{TOP_K}_overlap": TOP_K,
             f"top{TOP_K}_features": ", ".join(names[i] for i in np.argsort(-ref)[:TOP_K]),
             "macro_f1": round(f1_score(y0, model.predict(X0), average="macro",
                                        zero_division=0), 4)}]

    Xs, ys = np.asarray(shift["X_test"]), np.asarray(shift["y_test"])
    for b in sorted(np.unique(batches)):
        m = batches == b
        imp = importance(model, Xs[m])
        top = np.argsort(-imp)[:TOP_K]
        rows.append({
            "batch": int(b), "n_records": int(m.sum()),
            "spearman_rho": round(spearmanr(ref, imp)[0], 4),
            f"top{TOP_K}_overlap": len(ref_top & set(top)),
            f"top{TOP_K}_features": ", ".join(names[i] for i in top),
            "macro_f1": round(f1_score(ys[m], model.predict(Xs[m]), average="macro",
                                       zero_division=0), 4),
        })
        print(f"batch {int(b):2d}: rho={rows[-1]['spearman_rho']:.3f}  "
              f"top-{TOP_K} overlap={rows[-1][f'top{TOP_K}_overlap']}  "
              f"macro-F1={rows[-1]['macro_f1']:.3f}  (n={int(m.sum())})")

    res = pd.DataFrame(rows)
    res.to_csv(TAB_DIR / "T15_stability_by_batch.csv", index=False)

    later = res.iloc[1:].astype({"batch": int})
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(later["batch"], later["spearman_rho"], "o-", color="#3b6ea5",
             label="Spearman rho of feature importance vs. S0")
    ax1.plot(later["batch"], later["macro_f1"], "s--", color="#c0504d",
             label="Macro-F1 of the S0 model")
    ax1.set_xlabel("Batch (time)")
    ax1.set_ylim(min(0, later[["spearman_rho", "macro_f1"]].min().min() - 0.05), 1.05)
    ax1.set_xticks(later["batch"])
    ax1.legend(loc="lower left")
    ax1.set_title("Feature-importance stability and performance per future batch")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "T15_stability_by_batch.png", dpi=150)
    print(f"\nSaved {TAB_DIR / 'T15_stability_by_batch.csv'} and "
          f"{FIG_DIR / 'T15_stability_by_batch.png'}")


if __name__ == "__main__":
    main()
