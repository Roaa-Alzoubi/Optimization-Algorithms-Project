import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/gas_sensor_drift/Dataset"
FEATURE_TYPES = ["dR", "absdR", "EMAi_0.001", "EMAi_0.01", "EMAi_0.1", "EMAd_0.001", "EMAd_0.01", "EMAd_0.1"]
FEATURE_NAMES = [f"S{s:02d}_{t}" for s in range(1, 17) for t in FEATURE_TYPES]
CLASS_NAMES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
OLD_B, ADAPT_B, TEST_B = [1, 2, 3], [4, 5, 6], [7, 8, 9, 10]
SPLIT_NAMES = {0: "train", 1: "val", 2: "hist_test", 3: "adapt", 4: "test"}


def parse_dat(path, batch_id):
    ys, xs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            ys.append(int(parts[0].split(";")[0]) - 1)
            x = np.full(128, np.nan)
            for tok in parts[1:]:
                i, v = tok.split(":")
                x[int(i) - 1] = float(v)
            xs.append(x)
    return np.array(xs), np.array(ys), np.full(len(ys), batch_id)


def main():
    parts = [parse_dat(RAW / f"batch{b}.dat", b) for b in range(1, 11)]
    X_raw = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    batch = np.concatenate([p[2] for p in parts])
    N = X_raw.shape[0]

    idx_old = np.where(np.isin(batch, OLD_B))[0]
    idx_tr, idx_tmp = train_test_split(idx_old, test_size=0.40, stratify=y[idx_old], random_state=SEED)
    idx_val, idx_hist = train_test_split(idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=SEED)
    idx_adapt = np.where(np.isin(batch, ADAPT_B))[0]
    idx_new_test = np.where(np.isin(batch, TEST_B))[0]

    split = np.empty(N, dtype=np.int8)
    for code, idx in enumerate([idx_tr, idx_val, idx_hist, idx_adapt, idx_new_test]):
        split[idx] = code

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    prep.fit(X_raw[idx_tr])
    Xs = prep.transform(X_raw).astype(np.float32)

    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, ROOT / "models/preprocessor.joblib")
    np.savez_compressed(
        ROOT / "data/processed/base.npz",
        X=Xs,
        y=y.astype(np.int8),
        batch=batch.astype(np.int8),
        split=split,
    )
    with open(ROOT / "data/processed/base_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "data_version": "v2",
                "feature_names": FEATURE_NAMES,
                "class_names": CLASS_NAMES,
                "split_codes": SPLIT_NAMES,
                "seed": SEED,
                "old_batches": OLD_B,
                "adapt_batches": ADAPT_B,
                "test_batches": TEST_B,
            },
            f,
            indent=2,
        )
    print(f"Built base.npz: N={N}, train={len(idx_tr)}, val={len(idx_val)}, hist_test={len(idx_hist)}, adapt={len(idx_adapt)}, test={len(idx_new_test)}")


if __name__ == "__main__":
    main()
