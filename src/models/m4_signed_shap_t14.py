"""
Member 4 - XAI pipeline v2 (T14, T16-T19). Adds to xai_pipeline_tasks18_22.py,
does not replace it or overwrite its files.

Fixes over the first pipeline:
  1. SHAP from the OPTIMIZED classifier (T14): best T13 HPO model by val F1.
  2. One explainer model PER SCENARIO, fitted only on that scenario's own
     training data -> no leakage of the unseen class in S3, and concept-drift
     scenarios get new explanations after label flipping.
  3. Out-of-fold SHAP for training records (5-fold), so train and test
     attributions come from models that did not see those records.
  4. SIGNED SHAP for the predicted class + record_id + predicted_label (T16).
  5. XAI classifier retrained on SHAP (T18) and tuned with PSO on S0
     validation data (T19), for both signed and absolute encodings.
  6. Accuracy, macro-F1 and per-class recall for every scenario (T22).

Outputs:
  xai_datasets/signed_<model>/<scenario>_<part>_shap_signed.csv
  results/tables/T19_xai_results_<model>.csv
  results/tables/T19_xai_pso_params_<model>.json

Usage (from project root):
  python src/models/m4_signed_shap_t14.py              (best HPO model)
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
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

SEED = 42
XAI_DIR = ROOT / "xai_datasets"
TAB_DIR = ROOT / "results" / "tables"
HPO_FILE = TAB_DIR / "T13_hpo_best_models.json"
GAS = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
PSO_SPACE = [  # name, low, high, is_int
    ("n_estimators", 50, 300, True), ("max_depth", 3, 40, True),
    ("min_samples_split", 2, 20, True), ("min_samples_leaf", 1, 10, True),
    ("max_features", 0.05, 1.0, False)]


def gas_name(label, offset):
    """Labels in the processed data may start at 0 or 1."""
    i = int(label) - offset
    return GAS[i] if 0 <= i < len(GAS) else str(label)


def ga_feature_idx():
    header = pd.read_csv(XAI_DIR / "S0_baseline_train_shap.csv", nrows=0).columns
    names = [c[len("shap_"):] for c in header if c.startswith("shap_")]
    all_names = list(common.get_scenario("S0_baseline", ROOT)["feature_names"])
    return [all_names.index(n) for n in names]


def load_params(algo="best", baseline=False):
    """Optimized RF hyperparameters from T13, chosen by VALIDATION F1."""
    if baseline or not HPO_FILE.exists():
        return {"n_estimators": 200}, "rf200"
    hpo = json.loads(HPO_FILE.read_text())
    if algo == "best":
        algo = max(hpo, key=lambda a: hpo[a]["val_macro_f1"])
    print(f"Explainer = {algo}-optimized RF (val macro-F1 {hpo[algo]['val_macro_f1']})")
    return hpo[algo]["params"], algo


def rf(params):
    return RandomForestClassifier(**params, random_state=SEED, n_jobs=-1)


def shap_both(model, X):
    """Signed SHAP of the predicted class and mean |SHAP| over classes."""
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[..., None]
    pred = model.predict(X)
    ci = np.searchsorted(model.classes_, pred)
    return sv[np.arange(len(X)), :, ci], np.abs(sv).mean(axis=-1), pred


def oof_shap(params, X, y, k=5):
    """Out-of-fold SHAP: each training record is explained by a model that
    was not trained on it."""
    signed = np.zeros(X.shape, dtype=float)
    absmean = np.zeros(X.shape, dtype=float)
    pred = np.empty(len(y), dtype=np.asarray(y).dtype)
    folds = StratifiedKFold(k, shuffle=True, random_state=SEED)
    for tr, ho in folds.split(X, y):
        m = rf(params).fit(X[tr], y[tr])
        s, a, p = shap_both(m, X[ho])
        signed[ho], absmean[ho], pred[ho] = s, a, p
    return signed, absmean, pred


def metrics(y, pred, offset, labels, unseen):
    row = {"accuracy": round(accuracy_score(y, pred), 4),
           "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 4)}
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    for lab, r in zip(labels, rec):
        row[f"recall_{gas_name(lab, offset)}"] = round(r, 4)
    row["emerging_class_recall"] = (
        round(float(np.mean([rec[list(labels).index(u)] for u in unseen])), 4)
        if unseen else None)
    return row


def pso_tune(Xtr, ytr, Xva, yva, n_particles=8, n_iter=5):
    """PSO over RF hyperparameters, objective = 1 - validation macro-F1 (T10)."""
    rng = np.random.default_rng(SEED)
    lo = np.array([s[1] for s in PSO_SPACE], float)
    hi = np.array([s[2] for s in PSO_SPACE], float)

    def decode(v):
        return {n: (int(round(x)) if is_int else float(x))
                for (n, _, _, is_int), x in zip(PSO_SPACE, v)}

    def cost(v):
        m = rf(decode(v)).fit(Xtr, ytr)
        return 1 - f1_score(yva, m.predict(Xva), average="macro", zero_division=0)

    pos = rng.uniform(lo, hi, (n_particles, len(lo)))
    vel = np.zeros_like(pos)
    pbest, pcost = pos.copy(), np.array([cost(p) for p in pos])
    g = pbest[pcost.argmin()].copy()
    for _ in range(n_iter):
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = 0.7 * vel + 1.5 * r1 * (pbest - pos) + 1.5 * r2 * (g - pos)
        pos = np.clip(pos + vel, lo, hi)
        c = np.array([cost(p) for p in pos])
        better = c < pcost
        pbest[better], pcost[better] = pos[better], c[better]
        g = pbest[pcost.argmin()].copy()
    return decode(g), round(1 - pcost.min(), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="best", choices=["best", "GA", "PSO", "SA"])
    ap.add_argument("--baseline", action="store_true",
                    help="Use the team's fixed RF-200 as explainer")
    args = ap.parse_args()
    params, tag = load_params(args.algo, args.baseline)
    out_dir = XAI_DIR / f"signed_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    idx = ga_feature_idx()
    s0 = common.get_scenario("S0_baseline", ROOT, feature_idx=idx)
    names = list(s0["feature_names"])
    all_labels = np.unique(np.concatenate([s0["y_train"], s0["y_test"]]))
    offset = int(all_labels.min())
    print(f"{len(names)} GA features | labels {list(all_labels)} -> "
          + ", ".join(f"{l}={gas_name(l, offset)}" for l in all_labels))

    # 1) SHAP tables, one explainer per scenario (own training data only)
    shap_data = {}
    for sc_name in common.list_scenarios(ROOT):
        t0 = time.time()
        sc = common.get_scenario(sc_name, ROOT, feature_idx=idx)
        Xtr, ytr = np.asarray(sc["X_train"]), np.asarray(sc["y_train"])
        model = rf(params).fit(Xtr, ytr)
        parts = {"train": oof_shap(params, Xtr, ytr)}
        for part in ["val", "test"]:
            if f"X_{part}" in sc:
                parts[part] = shap_both(model, np.asarray(sc[f"X_{part}"]))
        for part, (signed, _, pred) in parts.items():
            df = pd.DataFrame(signed, columns=[f"shap_{n}" for n in names])
            df.insert(0, "record_id", np.arange(len(df)))
            df["predicted_label"] = pred
            df["target_label"] = np.asarray(sc[f"y_{part}"])
            df.to_csv(out_dir / f"{sc_name}_{part}_shap_signed.csv", index=False)
        unseen = sorted(set(np.unique(sc["y_test"])) - set(np.unique(ytr)))
        shap_data[sc_name] = (sc, parts, unseen)
        print(f"SHAP {sc_name:15s} done in {time.time() - t0:.1f}s"
              + (f" | unseen class(es): {[gas_name(u, offset) for u in unseen]}"
                 if unseen else ""))

    # 2) Tune the XAI classifier once on historical S0 data (T19)
    _, p0, _ = shap_data["S0_baseline"]
    tuned = {}
    for enc, k in [("signed", 0), ("absolute", 1)]:
        t0 = time.time()
        tuned[enc] = pso_tune(p0["train"][k], s0["y_train"], p0["val"][k], s0["y_val"])
        print(f"PSO tuning ({enc}): val F1 {tuned[enc][1]} in {time.time() - t0:.0f}s "
              f"-> {tuned[enc][0]}")
    (TAB_DIR / f"T19_xai_pso_params_{tag}.json").write_text(json.dumps(
        {e: {"params": p, "val_macro_f1": f} for e, (p, f) in tuned.items()}, indent=2))

    # 3) Evaluate every scenario (T18-T19, T22)
    rows = []
    for sc_name, (sc, parts, unseen) in shap_data.items():
        if "test" not in parts:
            continue
        yte = np.asarray(sc["y_test"])
        labels = np.unique(np.concatenate([sc["y_train"], yte]))
        for enc, k in [("signed", 0), ("absolute", 1)]:
            for kind, p in [("XAI retrained", {"n_estimators": 200}),
                            ("XAI optimized", tuned[enc][0])]:
                clf = rf(p).fit(parts["train"][k], sc["y_train"])
                pred = clf.predict(parts["test"][k])
                rows.append({"scenario": sc_name, "explainer": tag, "encoding": enc,
                             "model": kind,
                             **metrics(yte, pred, offset, labels, unseen)})
        r = [x for x in rows if x["scenario"] == sc_name]
        print(f"{sc_name:15s} " + "  ".join(
            f"{x['encoding'][:3]}/{x['model'][4:7]} F1={x['macro_f1']:.4f}" for x in r))

    res = pd.DataFrame(rows)
    out = TAB_DIR / f"T19_xai_results_{tag}.csv"
    res.to_csv(out, index=False)
    print(f"\nSaved SHAP tables to {out_dir}\nSaved results to {out}")


if __name__ == "__main__":
    main()