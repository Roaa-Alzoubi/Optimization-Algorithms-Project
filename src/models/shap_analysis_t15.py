"""
Member 4 - Task 15: XAI feature-contribution analysis.
Reads SHAP tables in xai_datasets/ and reports:
  1. Most influential features overall
  2. Feature importance per gas class
  3. Stability of feature importance under distribution shift
Usage (from project root): python src/models/shap_analysis_t15.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent.parent
XAI_DIR = ROOT / "xai_datasets"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
LABEL = "target_label"
REFERENCE = "S0_baseline"
PART = "test"
TOP_K = 5

GAS_NAMES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia",
             4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}


def load(scenario, part=PART):
    df = pd.read_csv(XAI_DIR / f"{scenario}_{part}_shap.csv")
    feats = [c for c in df.columns if c.startswith("shap_")]
    return df, feats


def importance(df, feats):
    return df[feats].abs().mean().sort_values(ascending=False)


def list_scenarios():
    names = sorted({p.name.rsplit(f"_{PART}_shap.csv", 1)[0]
                    for p in XAI_DIR.glob(f"*_{PART}_shap.csv")})
    if REFERENCE in names:
        names.remove(REFERENCE)
        names.insert(0, REFERENCE)
    return names


def short(name):
    return name.replace("shap_", "")


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = list_scenarios()
    if not scenarios:
        raise SystemExit(f"No *_{PART}_shap.csv files in {XAI_DIR}.")

    # 1) Global importance per scenario
    imp = {}
    for sc in scenarios:
        df, feats = load(sc)
        imp[sc] = importance(df, feats)
    imp_df = pd.DataFrame(imp)
    imp_df = imp_df.loc[imp_df[REFERENCE].sort_values(ascending=False).index]
    imp_df.index = [short(i) for i in imp_df.index]
    imp_df.to_csv(TAB_DIR / "T15_feature_importance.csv", index_label="feature")

    ref = imp_df[REFERENCE]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ref.index[::-1], ref.values[::-1], color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global feature importance ({REFERENCE}, {PART})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "T15_global_importance.png", dpi=150)
    plt.close(fig)

    # 2) Importance per gas class
    df, feats = load(REFERENCE)
    by_cls = df.groupby(LABEL)[feats].apply(lambda g: g.abs().mean())
    by_cls.columns = [short(c) for c in by_cls.columns]
    by_cls = by_cls[ref.index]
    by_cls.index = [f"{int(c)} {GAS_NAMES.get(int(c), '')}".strip()
                    for c in by_cls.index]
    by_cls.to_csv(TAB_DIR / "T15_importance_by_class.csv", index_label="class")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(by_cls.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(by_cls.shape[1]), by_cls.columns, rotation=60, ha="right")
    ax.set_yticks(range(by_cls.shape[0]), by_cls.index)
    ax.set_title(f"Mean |SHAP| per gas class ({REFERENCE}, {PART})")
    fig.colorbar(im, ax=ax, label="Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "T15_importance_by_class.png", dpi=150)
    plt.close(fig)

    # 3) Stability of feature importance under shift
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
    stab.to_csv(TAB_DIR / "T15_importance_stability.csv", index=False)

    if not stab.empty:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(stab["scenario"], stab["spearman_rho"], color="#3b6ea5")
        ax.axhline(1.0, ls="--", c="grey", lw=1)
        ax.set_ylim(min(0, stab["spearman_rho"].min() - 0.1), 1.05)
        ax.set_ylabel("Spearman rho vs. " + REFERENCE)
        ax.set_title("Stability of feature-importance ranking under shift")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "T15_importance_stability.png", dpi=150)
        plt.close(fig)

    print(f"Top {TOP_K} features ({REFERENCE}):", ", ".join(ref.index[:TOP_K]))
    print("\nStability vs.", REFERENCE)
    print(stab.drop(columns=[f"top{TOP_K}_features"]).to_string(index=False))
    print(f"\nSaved tables to {TAB_DIR} and figures to {FIG_DIR}")


if __name__ == "__main__":
    main()