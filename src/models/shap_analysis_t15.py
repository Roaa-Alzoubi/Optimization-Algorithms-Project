"""
Member 4 - Task 15: XAI feature-contribution analysis.

Reads the official SHAP tables in xai_datasets/signed_PSO/ (made by
m4_signed_shap_t14.py: one explainer per scenario, retrained on that
scenario's training data) and answers:
  1. Which features are most influential overall?            (T15)
  2. Which features matter for each gas class?                (T15)
  3. Do the influential features stay stable when the data
     shifts? (tests the project hypothesis)                   (T15, T21, T23)

Outputs:
  results/tables/T15_feature_importance.csv
  results/tables/T15_importance_by_class.csv
  results/tables/T15_importance_stability.csv
  results/figures/T15_global_importance.png
  results/figures/T15_importance_by_class.png
  results/figures/T15_importance_stability.png

Usage (from the project root):
  python src/models/shap_analysis_t15.py                     (official tables)
  python src/models/shap_analysis_t15.py --dir xai_datasets  (first-version tables)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent.parent
XAI_DIR = ROOT / "xai_datasets" / "signed_PSO"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
LABEL = "target_label"
REFERENCE = "S0_baseline"   # historical (old) data
PART = "test"               # compare held-out records only
TOP_K = 5

GAS = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
SUFFIX = "_shap_signed.csv"
OUT_TAG = ""


def gas_name(label, offset):
    """Labels in the processed data may start at 0 or 1."""
    i = int(label) - offset
    return GAS[i] if 0 <= i < len(GAS) else str(label)


def load(scenario, part=PART):
    df = pd.read_csv(XAI_DIR / f"{scenario}_{part}{SUFFIX}")
    feats = [c for c in df.columns if c.startswith("shap_")]
    return df, feats


def importance(df, feats):
    """Mean |SHAP| per feature (works for signed or absolute tables)."""
    return df[feats].abs().mean().sort_values(ascending=False)


def list_scenarios():
    names = sorted({p.name.rsplit(f"_{PART}{SUFFIX}", 1)[0]
                    for p in XAI_DIR.glob(f"*_{PART}{SUFFIX}")})
    if REFERENCE in names:
        names.remove(REFERENCE)
        names.insert(0, REFERENCE)
    return names


def short(name):
    return name.replace("shap_", "")


def main():
    global XAI_DIR, SUFFIX, OUT_TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None,
                    help="Folder of SHAP tables (default: xai_datasets/signed_PSO)")
    args = ap.parse_args()
    if args.dir:
        XAI_DIR = (ROOT / args.dir).resolve()
        SUFFIX = ("_shap_signed.csv" if any(XAI_DIR.glob("*_shap_signed.csv"))
                  else "_shap.csv")
        OUT_TAG = "_" + XAI_DIR.name
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = list_scenarios()
    if not scenarios:
        raise SystemExit(f"No *_{PART}{SUFFIX} files in {XAI_DIR}. "
                         "Run m4_signed_shap_t14.py first.")

    # 1) Global importance per scenario
    imp = {}
    for sc in scenarios:
        df, feats = load(sc)
        imp[sc] = importance(df, feats)
    imp_df = pd.DataFrame(imp)
    imp_df = imp_df.loc[imp_df[REFERENCE].sort_values(ascending=False).index]
    imp_df.index = [short(i) for i in imp_df.index]
    imp_df.to_csv(TAB_DIR / f"T15_feature_importance{OUT_TAG}.csv", index_label="feature")

    ref = imp_df[REFERENCE]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ref.index[::-1], ref.values[::-1], color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global feature importance ({REFERENCE}, {PART})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"T15_global_importance{OUT_TAG}.png", dpi=150)
    plt.close(fig)

    # 2) Importance per gas class (reference data)
    df, feats = load(REFERENCE)
    by_cls = df.groupby(LABEL)[feats].apply(lambda g: g.abs().mean())
    by_cls.columns = [short(c) for c in by_cls.columns]
    by_cls = by_cls[ref.index]
    offset = int(df[LABEL].min())
    by_cls.index = [f"{int(c)} {gas_name(c, offset)}" for c in by_cls.index]
    by_cls.to_csv(TAB_DIR / f"T15_importance_by_class{OUT_TAG}.csv", index_label="class")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(by_cls.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(by_cls.shape[1]), by_cls.columns, rotation=60, ha="right")
    ax.set_yticks(range(by_cls.shape[0]), by_cls.index)
    ax.set_title(f"Mean |SHAP| per gas class ({REFERENCE}, {PART})")
    fig.colorbar(im, ax=ax, label="Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"T15_importance_by_class{OUT_TAG}.png", dpi=150)
    plt.close(fig)

    # 3) Stability of influential features under shift
    rows = []
    ref_top = set(ref.index[:TOP_K])
    for sc in scenarios[1:]:
        other = imp_df[sc]
        rho, p = spearmanr(ref.values, other.values)
        other_top = set(other.sort_values(ascending=False).index[:TOP_K])
        rows.append({
            "scenario": sc,
            "spearman_rho": round(rho, 4),
            "p_value": round(p, 4),
            f"top{TOP_K}_overlap": len(ref_top & other_top),
            f"top{TOP_K}_features": ", ".join(
                other.sort_values(ascending=False).index[:TOP_K]),
            "mean_abs_shap_ratio": round(other.sum() / ref.sum(), 4),
        })
    stab = pd.DataFrame(rows)
    stab.to_csv(TAB_DIR / f"T15_importance_stability{OUT_TAG}.csv", index=False)

    if not stab.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(stab["scenario"], stab["spearman_rho"], color="#3b6ea5")
        ax.axhline(1.0, ls="--", c="grey", lw=1)
        ax.set_ylim(min(0, stab["spearman_rho"].min() - 0.1), 1.05)
        ax.set_ylabel("Spearman rho vs. " + REFERENCE)
        ax.set_title("Stability of feature-importance ranking under shift")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"T15_importance_stability{OUT_TAG}.png", dpi=150)
        plt.close(fig)

    print(f"Top {TOP_K} features ({REFERENCE}):", ", ".join(ref.index[:TOP_K]))
    print("\nStability vs.", REFERENCE)
    print(stab.drop(columns=[f"top{TOP_K}_features"]).to_string(index=False))
    print(f"\nSaved tables to {TAB_DIR} and figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
