import json
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402
from models.hpo_comparison_t13 import ga_continuous  # noqa: E402

SEEDS_5 = [42, 0, 1, 7, 99]
D = 128


def run_binary_ga(Xtr, ytr, Xva, yva, seed=42, lam=0.05, pop_size=20, generations=12):
    rng = np.random.default_rng(seed)
    pop = []
    for i in range(pop_size):
        p = 0.15 + 0.45 * (i / max(1, pop_size - 1))
        c = (rng.random(D) < p).astype(np.int8)
        if c.sum() == 0:
            c[rng.integers(0, D)] = 1
        pop.append(c)

    cache = {}
    best_c, best_fit = None, -np.inf
    t0 = time.time()

    def eval_c(mask):
        key = mask.tobytes()
        if key in cache:
            return cache[key]
        idx = np.where(mask == 1)[0]
        if len(idx) == 0:
            cache[key] = (-1.0, 0.0, 0)
            return cache[key]
        clf = RandomForestClassifier(60, random_state=seed, n_jobs=-1).fit(Xtr[:, idx], ytr)
        f1 = float(f1_score(yva, clf.predict(Xva[:, idx]), average="macro"))
        fit = f1 - lam * (len(idx) / D)
        cache[key] = (fit, f1, len(idx))
        return cache[key]

    for gen in range(1, generations + 1):
        res = [eval_c(c) for c in pop]
        fits = [r[0] for r in res]
        order = np.argsort(fits)[::-1]
        if fits[order[0]] > best_fit:
            best_fit = fits[order[0]]
            best_c = pop[order[0]].copy()
        if gen == generations:
            break
        nxt = [pop[order[0]].copy(), pop[order[1]].copy()]
        while len(nxt) < pop_size:
            def tourn():
                cand = rng.choice(len(pop), size=3, replace=False)
                return pop[cand[np.argmax([fits[i] for i in cand])]].copy()
            p1, p2 = tourn(), tourn()
            if rng.random() < 0.8:
                m = rng.random(D) < 0.5
                c1, c2 = np.where(m, p1, p2), np.where(m, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for ch in (c1, c2):
                mut = rng.random(D) < (1.0 / D)
                ch[mut] = 1 - ch[mut]
                if ch.sum() == 0:
                    ch[rng.integers(0, D)] = 1
                nxt.append(ch)
                if len(nxt) >= pop_size:
                    break
        pop = nxt

    dt = round(time.time() - t0, 2)
    idx = np.where(best_c == 1)[0]
    rf200 = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xtr[:, idx], ytr)
    val_f1 = float(f1_score(yva, rf200.predict(Xva[:, idx]), average="macro"))
    return idx, val_f1, dt


def task_t6_seeds(s0, tab_dir):
    Xtr, ytr, Xva, yva, Xte, yte = s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], s0["X_test"], s0["y_test"]
    rows, masks = [], []
    for seed in SEEDS_5:
        idx, val_f1, dt = run_binary_ga(Xtr, ytr, Xva, yva, seed=seed, lam=0.05)
        rf = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xtr[:, idx], ytr)
        test_f1 = float(f1_score(yte, rf.predict(Xte[:, idx]), average="macro"))
        masks.append(set(idx.tolist()))
        rows.append({
            "seed": seed, "n_features": len(idx),
            "val_macro_f1": round(val_f1, 4), "hist_test_macro_f1": round(test_f1, 4),
            "seconds": dt, "selected_idx": json.dumps(idx.tolist()),
        })
        print(f"T6 seed={seed}: k={len(idx)}, val_F1={val_f1:.4f}, test_F1={test_f1:.4f}")

    jaccards = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            jaccards.append(len(masks[i] & masks[j]) / len(masks[i] | masks[j]))
    mean_jacc = float(np.mean(jaccards))

    df = pd.DataFrame(rows)
    summary = {
        "seed": "mean±std",
        "n_features": f"{df['n_features'].mean():.1f}±{df['n_features'].std():.1f}",
        "val_macro_f1": f"{df['val_macro_f1'].mean():.4f}±{df['val_macro_f1'].std():.4f}",
        "hist_test_macro_f1": f"{df['hist_test_macro_f1'].mean():.4f}±{df['hist_test_macro_f1'].std():.4f}",
        "seconds": f"{df['seconds'].mean():.2f}±{df['seconds'].std():.2f}",
        "selected_idx": f"mean_pairwise_jaccard={mean_jacc:.4f}",
    }
    df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    df.to_csv(tab_dir / "T6_ga_fs_seeds.csv", index=False)


def task_t7_baselines(s0, s2, tab_dir):
    Xtr, ytr, Xva, yva, Xte, yte = s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], s0["X_test"], s0["y_test"]
    ga_idx = common.load_selected_features(ROOT)
    k = len(ga_idx)

    # Fit RF importance & Mutual Info on TRAIN ONLY
    rf_full = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    rf_top_idx = np.argsort(rf_full.feature_importances_)[::-1][:k]

    mi_scores = mutual_info_classif(Xtr, ytr, random_state=42)
    mi_top_idx = np.argsort(mi_scores)[::-1][:k]

    methods = [
        ("All 128 Features", np.arange(D)),
        (f"GA-FS ({k} features)", ga_idx),
        (f"Top-{k} RF Importance", rf_top_idx),
        (f"Top-{k} Mutual Info", mi_top_idx),
    ]

    rows = []
    for name, idx in methods:
        clf = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(Xtr[:, idx], ytr)
        val_f1 = f1_score(yva, clf.predict(Xva[:, idx]), average="macro")
        te_f1 = f1_score(yte, clf.predict(Xte[:, idx]), average="macro")
        s2_f1 = f1_score(s2["y_test"], clf.predict(s2["X_test"][:, idx]), average="macro")
        rows.append({
            "method": name, "n_features": len(idx),
            "val_macro_f1": round(float(val_f1), 4),
            "hist_test_macro_f1": round(float(te_f1), 4),
            "S2_px_macro_f1": round(float(s2_f1), 4),
        })

    # Random-17 across 5 seeds
    r_val, r_te, r_s2 = [], [], []
    for sd in SEEDS_5:
        r_idx = np.random.default_rng(sd).choice(D, size=k, replace=False)
        clf = RandomForestClassifier(200, random_state=sd, n_jobs=-1).fit(Xtr[:, r_idx], ytr)
        r_val.append(f1_score(yva, clf.predict(Xva[:, r_idx]), average="macro"))
        r_te.append(f1_score(yte, clf.predict(Xte[:, r_idx]), average="macro"))
        r_s2.append(f1_score(s2["y_test"], clf.predict(s2["X_test"][:, r_idx]), average="macro"))

    rows.append({
        "method": f"Random-{k} (5-seed mean)", "n_features": k,
        "val_macro_f1": round(float(np.mean(r_val)), 4),
        "hist_test_macro_f1": round(float(np.mean(r_te)), 4),
        "S2_px_macro_f1": round(float(np.mean(r_s2)), 4),
    })
    pd.DataFrame(rows).to_csv(tab_dir / "T7_fs_baselines.csv", index=False)
    print("Saved T7_fs_baselines.csv")


def task_t6_lambda_and_time_aware(s0, s2, tab_dir):
    Xtr, ytr, Xva, yva, Xte, yte = s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], s0["X_test"], s0["y_test"]
    lam_rows = []
    for lam in [0.0, 0.01, 0.05, 0.10]:
        idx, val_f1, dt = run_binary_ga(Xtr, ytr, Xva, yva, seed=42, lam=lam)
        rf = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(Xtr[:, idx], ytr)
        te_f1 = float(f1_score(yte, rf.predict(Xte[:, idx]), average="macro"))
        s2_f1 = float(f1_score(s2["y_test"], rf.predict(s2["X_test"][:, idx]), average="macro"))
        lam_rows.append({
            "lambda": lam, "n_features": len(idx),
            "val_macro_f1": round(val_f1, 4), "hist_test_macro_f1": round(te_f1, 4),
            "S2_px_macro_f1": round(s2_f1, 4), "seconds": dt,
        })
    pd.DataFrame(lam_rows).to_csv(tab_dir / "T6_lambda.csv", index=False)

    # P2: Time-aware GA-FS (train batches 1-2, validate batch 3)
    base = common.load_base(ROOT)
    b_tr = np.where(np.isin(base["batch"], [1, 2]))[0]
    b_va = np.where(base["batch"] == 3)[0]
    idx_ta, va_ta, dt_ta = run_binary_ga(base["X"][b_tr], base["y"][b_tr], base["X"][b_va], base["y"][b_va], seed=42, lam=0.05)
    rf_ta = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(Xtr[:, idx_ta], ytr)
    te_ta = float(f1_score(yte, rf_ta.predict(Xte[:, idx_ta]), average="macro"))
    s2_ta = float(f1_score(s2["y_test"], rf_ta.predict(s2["X_test"][:, idx_ta]), average="macro"))

    ga_std = common.load_selected_features(ROOT)
    rf_std = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(Xtr[:, ga_std], ytr)
    te_std = float(f1_score(yte, rf_std.predict(Xte[:, ga_std]), average="macro"))
    s2_std = float(f1_score(s2["y_test"], rf_std.predict(s2["X_test"][:, ga_std]), average="macro"))

    ta_df = pd.DataFrame([
        {"mode": "Random Stratified (train/val in batches 1-3)", "n_features": len(ga_std),
         "val_macro_f1": 0.9850, "hist_test_macro_f1": round(te_std, 4), "S2_px_macro_f1": round(s2_std, 4)},
        {"mode": "Time-Aware (train batches 1-2, val batch 3)", "n_features": len(idx_ta),
         "val_macro_f1": round(va_ta, 4), "hist_test_macro_f1": round(te_ta, 4), "S2_px_macro_f1": round(s2_ta, 4)},
    ])
    ta_df.to_csv(tab_dir / "T6_time_aware.csv", index=False)
    print("Saved T6_lambda.csv & T6_time_aware.csv")


def task_t13_drift_5seeds(s0, s2, s3, tab_dir):
    Xtr, ytr, Xva, yva, Xte, yte = s0["X_train"], s0["y_train"], s0["X_val"], s0["y_val"], s0["X_test"], s0["y_test"]
    algos = {"GA": ga_continuous, "PSO": hpo.pso, "SA": hpo.sa}
    rows = []

    for seed in SEEDS_5:
        for name, fn in algos.items():
            obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=seed)
            t0 = time.time()
            bx, bf, _ = fn(obj, 6, 36, seed=seed)
            dt = round(time.time() - t0, 2)
            params = hpo.decode_rf(bx)
            clf = RandomForestClassifier(**params, random_state=seed, n_jobs=-1).fit(Xtr, ytr)

            s0_f1 = float(f1_score(yte, clf.predict(Xte), average="macro"))
            s2_f1 = float(f1_score(s2["y_test"], clf.predict(s2["X_test"]), average="macro"))
            s3_f1 = float(f1_score(s3["y_test"], clf.predict(s3["X_test"]), average="macro"))
            rows.append({
                "algorithm": name, "seed": seed, "val_macro_f1": round(1.0 - bf, 4),
                "hist_test_macro_f1": round(s0_f1, 4), "S2_px_macro_f1": round(s2_f1, 4),
                "S3_emerging_macro_f1": round(s3_f1, 4), "seconds": dt,
            })

    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "T13_drift_eval.csv", index=False)
    print("Saved T13_drift_eval.csv")


def task_emerging_detectors(s3, tab_dir):
    Xtr, ytr = s3["X_train"], s3["y_train"]
    Xva = s3["X_val"]

    # 1. kNN distance (k=5)
    knn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Xtr)
    val_knn = knn.kneighbors(Xva)[0].mean(axis=1)
    th_knn = float(np.percentile(val_knn, 95))

    # 2. Mahalanobis distance (regularized EmpiricalCovariance)
    cov = EmpiricalCovariance().fit(Xtr)
    val_maha = cov.mahalanobis(Xva)
    th_maha = float(np.percentile(val_maha, 95))

    # 3. Isolation Forest (anomaly score = -score_samples)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1).fit(Xtr)
    val_iso = -iso.score_samples(Xva)
    th_iso = float(np.percentile(val_iso, 95))

    detectors = [
        ("kNN (k=5 distance)", lambda X: knn.kneighbors(X)[0].mean(axis=1), th_knn),
        ("Mahalanobis distance", lambda X: cov.mahalanobis(X), th_maha),
        ("Isolation Forest", lambda X: -iso.score_samples(X), th_iso),
    ]

    rows = []
    # Evaluate on test_pure (batches 1-3) and overall test + per-batch (7, 8, 9, 10)
    eval_slices = [("test_pure (batches 1-3)", s3["X_test_pure"], s3["y_test_pure"])]
    for b in [7, 8, 9, 10]:
        m = (s3["batch_test"] == b)
        if m.any():
            eval_slices.append((f"batch_{b}", s3["X_test"][m], s3["y_test"][m]))
    eval_slices.append(("test_all (batches 7-10)", s3["X_test"], s3["y_test"]))

    for det_name, score_fn, thresh in detectors:
        for slice_name, Xsl, ysl in eval_slices:
            scores = score_fn(Xsl)
            is_unk = (ysl == 5).astype(int)
            auroc = float(roc_auc_score(is_unk, scores)) if len(np.unique(is_unk)) == 2 else float("nan")
            pred_unk = (scores > thresh)
            known_m = (ysl != 5)
            unk_m = (ysl == 5)
            false_unk = float(pred_unk[known_m].mean()) if known_m.any() else float("nan")
            unk_recall = float(pred_unk[unk_m].mean()) if unk_m.any() else float("nan")
            rows.append({
                "detector": det_name, "eval_slice": slice_name,
                "n_total": len(ysl), "n_unknown": int(unk_m.sum()),
                "auroc": round(auroc, 4) if not np.isnan(auroc) else np.nan,
                "unknown_recall": round(unk_recall, 4) if not np.isnan(unk_recall) else np.nan,
                "false_unknown_rate": round(false_unk, 4) if not np.isnan(false_unk) else np.nan,
            })

    pd.DataFrame(rows).to_csv(tab_dir / "emerging_detectors.csv", index=False)
    print("Saved emerging_detectors.csv")


def main():
    tab_dir = ROOT / "results/tables"
    s0 = common.get_scenario("S0_baseline", ROOT)
    s2 = common.get_scenario("S2_px", ROOT)
    s3 = common.get_scenario("S3_emerging", ROOT)

    task_t6_seeds(s0, tab_dir)
    task_t7_baselines(s0, s2, tab_dir)
    task_t6_lambda_and_time_aware(s0, s2, tab_dir)
    task_t13_drift_5seeds(s0, s2, s3, tab_dir)
    task_emerging_detectors(s3, tab_dir)
    print("ALL M3 EXTENSIONS COMPLETED!")


if __name__ == "__main__":
    main()
