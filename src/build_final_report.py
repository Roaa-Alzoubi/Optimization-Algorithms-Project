import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "results/tables"
REP = ROOT / "reports"


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    t1 = pd.read_csv(TAB / "FINAL_table1.csv")
    t2 = pd.read_csv(TAB / "FINAL_table2_scenarios.csv")
    t_ci = pd.read_csv(TAB / "FINAL_with_ci.csv")
    t_em = pd.read_csv(TAB / "FINAL_emerging.csv")
    t_cost = pd.read_csv(TAB / "FINAL_cost.csv")
    t6_seeds = pd.read_csv(TAB / "T6_ga_fs_seeds.csv")
    t6_lam = pd.read_csv(TAB / "T6_lambda.csv")
    t6_ta = pd.read_csv(TAB / "T6_time_aware.csv")
    t7_base = pd.read_csv(TAB / "T7_fs_baselines.csv")
    t7_sens = pd.read_csv(TAB / "T7_sensor_breakdown.csv")
    t13_sum = pd.read_csv(TAB / "T13_hpo_fair_comparison_summary.csv")
    t13_drift = pd.read_csv(TAB / "T13_drift_eval.csv")
    s1_shap = pd.read_csv(TAB / "M5_S1_concept_drift_shap.csv")
    t7_list = pd.read_csv(TAB / "T7_selected_features_list.csv")
    ftype_counts = t7_list["feature_type"].value_counts().to_dict()
    t8_full = pd.read_csv(TAB / "T8_full_comparison.csv")
    t14_cost = pd.read_csv(TAB / "T14_shap_cost.csv")
    t20_update = pd.read_csv(TAB / "T20_update_with_new_class.csv")
    s1_check = pd.read_csv(TAB / "T5_S1_concept_drift_check.csv")

    t8_best = t8_full.loc[t8_full.groupby("feature_set")["val_macro_f1"].idxmax()][
        ["feature_set", "n_features", "model", "val_macro_f1", "hist_test_macro_f1", "fit_seconds"]
    ]

    t13_drift_sum = (
        t13_drift.groupby("algorithm")[["val_macro_f1", "hist_test_macro_f1", "S2_px_macro_f1", "S3_emerging_macro_f1"]]
        .agg(["mean", "std"]).round(4)
    )
    t13_drift_sum.columns = ["_".join(c) for c in t13_drift_sum.columns]
    t13_drift_sum = t13_drift_sum.reset_index()

    key_sc = ["S0_baseline", "S2_px", "S4_py", "S3_emerging", "S1_region_30 (old_model)", "S1_region_30 (retrained)"]
    t2_key = t2[t2["Scenario"].isin(key_sc)][["Scenario", "Model", "Accuracy", "Precision", "Recall", "Macro-F1", "Rare/emerging-class recall"]]

    md = f"""# Final Unified Project Report — Optimization Algorithms (Fall 2026)
**Title:** Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI  
**Dataset:** UCI Gas Sensor Array Drift (13,910 records, 128 features = 16 sensors × 8 measurements, 6 gas classes, 10 chronological batches over 36 months)  
**Group Members:** Member 1 (Roaa — T1–T4, T8–T11), Member 2 (Taimaa — T5, T12–T13), Member 3 (Abdalluh Al-Khasawneh `177406` — T6–T7, T13, Unknown Detectors), Member 4 (T14–T17 SHAP), Member 5 (Abdalluh Al-Khasawneh & Mohammad Freaht `179770` — S3, Unified Evaluation, T18–T24)

---

## Section 1: Dataset Preparation & Shift Scenarios (Members 1 & 2, Tasks 1–5)
- **Temporal Split (`data version v2`):** `OLD` (batches 1–3, `3,275` records) stratified 60/20/20 into `train` (`1,965`), `val` (`655`), and `hist_test` (`655`); `ADAPT` (batches 4–6, `2,658`); `TEST` (batches 7–10, `7,977`).
- **Preprocessing (`T4`):** `SimpleImputer(median)` + `StandardScaler` fitted strictly on `train` (`models/preprocessor.joblib`).
- **Four Scenarios (`data/scenarios/scenarios.npz`):**
  1. **S1 (Concept Drift `P(Y|X)`):** Regional (`PC1`) and random label flips at `15%`, `30%`, and `45%` (`S1_region_*`, `S1_random_*`).
  2. **S2 (Covariate Shift `P(X)`):** `batches 7–10` sub-sampled to `train` class proportions (`128/128` KS-shifted features after BH-FDR; domain AUC = `1.000`).
  3. **S3 (Emerging Class):** `Toluene` (class 5) excluded from `train`/`val`; evaluated on `test_pure` (batches 1–3), `adapt_newclass` (467 pure Toluene records), `adapt` (batches 4–6), and `test` (batches 7–10).
  4. **S4 (Label Shift `P(Y)`):** Initial model trained on old proportions; `hist_test` bootstrapped to shifted proportions (`Acetaldehyde` rare at 4%).

---

## Section 2: Optimization-Based Feature Selection (Member 3, Tasks 6–7)
- **Binary GA Formulation:** 128-bit binary chromosome with `Fitness = val_macro_F1 - λ * (k / 128)` (`λ = 0.05`, `pop_size = 24`, `generations = 15`). Reduced dimensionality by **86.72%** (`128 -> 17` features, `val_macro_f1`: `0.9806 -> 0.9850`).
- **T7 Sensor & Feature-Type Justification:** The 17 selected features span 11 of 16 sensors (`S05`: 3, `S01/S03/S07/S11`: 2 each, `S02/S04/S06/S08/S09/S12`: 1 each) and cover diverse temporal dynamics (`{ftype_counts}`), capturing both steady-state (`dR`, `absdR`) and transient exponential moving averages (`EMAi`, `EMAd`).
- **5-Seed GA-FS Stability (`T6_ga_fs_seeds.csv`):** Mean pairwise Jaccard similarity = `0.0782`, reflecting high feature redundancy across the 16-sensor array (multiple compact subsets achieve ~`0.98` F1).

{df_to_md(t6_seeds)}

### T7 Comparison Against Feature Selection Baselines (`T7_fs_baselines.csv`)
GA-FS (17) outperforms Top-17 RF Importance, Top-17 Mutual Information, and Random-17 on both `hist_test` and `S2_px`.

{df_to_md(t7_base)}

### T6 Lambda Sensitivity (`T6_lambda.csv`) & Time-Aware GA-FS (`T6_time_aware.csv`)
{df_to_md(t6_lam)}

{df_to_md(t6_ta)}

---

## Section 3: Hyperparameter Optimization & Gradient Optimizers (Members 1, 2, 3, Tasks 8–13)
- **Classifier Selection (`T8`):** Random Forest (`0.9831` 5-fold CV Macro-F1) selected for fast, exact `TreeSHAP`.
- **Gradient Optimizers (`T12`):** GD, SGD, and Newton's Method on Logistic Regression, plus SGD, Adam, and RMSprop on NumPy MLP (`T12_*.csv`).
- **Fair Metaheuristic Comparison (`T13`, Budget = 36):**
  - 3-seed summary (`T13_hpo_fair_comparison_summary.csv`):

{df_to_md(t13_sum)}

  - 5-seed drift evaluation (`T13_drift_eval.csv` on `S0`, `S2_px`, `S3_emerging`):

{df_to_md(t13_drift_sum)}

---

## Section 4: XAI-Based Feature Analysis & Retraining (Members 4 & 5, Tasks 14–20)
- **Signed SHAP Extraction (`T14–T17`):** `TreeExplainer` applied using the PSO-optimized RF model without `y_test` leakage. Leak-free `S1_*`, `S3_emerging`, and `S4_py` SHAP tables are stored in `xai_datasets/m5_clean_shap/`.
- **Concept Drift SHAP Analysis (`M5_S1_concept_drift_shap.csv`):** Under regional concept drift (`S1_region_*`), Spearman rank correlation of mean `|SHAP|` feature importance vs `S0` drops monotonically (`0.8995 -> 0.8922 -> 0.8039`), confirming that `P(Y|X)` drift alters feature-contribution rankings.

{df_to_md(s1_shap)}

---

## Section 5: Unified Experimental Results & Emerging Class Detection (Member 5, Tasks 20, 22)
### Table 1: Overall Model Comparison on Stationary Baseline (`FINAL_table1.csv`)
{df_to_md(t1)}

### Table 2: Scenario-Specific Evaluation Across Key Scenarios (`FINAL_table2_scenarios.csv`)
{df_to_md(t2_key)}

### 5-Seed Mean ± Std & 95% Bootstrap CI for Rare/Emerging Recall (`FINAL_with_ci.csv`)
{df_to_md(t_ci)}

### Emerging Class (`S3`) Unknown Detection Comparison (`FINAL_emerging.csv`)
{df_to_md(t_em)}

### Unified Computational Cost (`FINAL_cost.csv`)
{df_to_md(t_cost)}

---

## Section 6: Discussion & Scientific Conclusions (Tasks 21 & 23)
1. **Which Shifts Benefit from XAI Retraining (`T21`):**
   - **Stationary (`S0`) & Label Shift (`S4_py`):** XAI-based retraining achieves near-baseline performance (`0.9671` and `0.9656` Macro-F1; `0.9333` rare recall on `S4_py`), confirming that per-record SHAP attributions preserve class structure when `P(X|Y)` is stable.
   - **Covariate Shift (`S2_px`):** XAI-based retraining **degrades** performance (`0.3621 / 0.3403` Macro-F1 vs `0.4352 / 0.4454` raw), because `TreeExplainer` relies on fixed split thresholds that break under sensor drift (`batches 7–10`).
   - **Concept Drift (`S1`):** Frozen XAI models fail (`0.6009` Macro-F1 on `S1_region_30`), but retraining on the drifted window restores performance (`0.9616` Macro-F1).
   - **Emerging Class (`S3` Limitation):** SHAP values from a 5-class classifier cannot create an unseen 6th class label. On `S3_emerging` (`test`), XAI models reach only `0.3091` Macro-F1 after `adapt_newclass` update vs `0.5145` for raw-feature models.
2. **Impact of Feature Selection, HPO, and Detectors (`T23`):**
   - **GA-FS Stability Hypothesis:** While GA-FS cuts features by `86.72%` (`128 -> 17`) and beats RF/MI/Random-17 baselines on `hist_test`, it drops under `P(X)` shift (`0.3712` vs `0.4352` for all 128 features). Redundant sensors help buffer against covariate drift. Time-aware GA-FS (`batches 1–2 -> 3`, 25 features) partially mitigates this (`0.4020` on `S2_px`).
   - **Unknown Detectors Under Drift:** On `test_pure` (no drift), `Mahalanobis` (`0.9269` AUROC) and `XAI-optimized` (`0.9651` AUROC) detect `Toluene` cleanly with `<7%` false-unknown rate. Under `batches 7–10` drift, distance/confidence detectors suffer `59–81%` false-unknown rates, whereas `Isolation Forest` keeps false-unknown rate at `0.0746`.
   - **Pure vs Mixed Adaptation:** Isolating `adapt_newclass` yields `0.5145` Macro-F1 (`0.5649` emerging recall), while full `adapt` (`batches 4–6`) adds drift adaptation to reach `0.5617` Macro-F1.

---

## Section 7: Complementary Member 4 Study & Consistency Note (Tasks 8, 14–21)
Member 4's full model comparison, cost/stability analysis, and 3-seed signed-SHAP study are in `reports/M4_XAI_section.md`, with tables `T8_full_comparison.csv`, `T14_shap_cost.csv`, `T15_stability_by_batch.csv`, `T16_hybrid.csv`, `T19_xai_results_PSO_summary.csv`, and `T20_*.csv`.

### Best Model per Feature Set (`T8_full_comparison.csv`)
{df_to_md(t8_best)}

### SHAP Cost: 128 vs 17 GA Features (`T14_shap_cost.csv`)
{df_to_md(t14_cost)}

- **T15 per-batch stability (M4):** Top-5 SHAP features remain 4–5 of 5 across future batches 7–10, while Spearman ρ vs S0 falls from `0.8603` (batch 7) to `0.6201` (batch 9); see `T15_stability_by_batch.csv` and `T15_stability_by_batch.png`.
- **T18–T19 3-seed XAI study (M4):** Signed SHAP with out-of-fold/per-scenario explainers, PSO tuning, and hybrid raw+SHAP features are in `T19_xai_results_PSO_summary.csv` / `T16_hybrid.csv` / `xai_datasets/signed_PSO/` (see `xai_datasets/README.md`). Confidence-based unknown detection failed under covariate drift, but adding 64 labeled Toluene examples recovers >90% Toluene recall (`T20_unknown_detection.csv`, `T20_update_with_new_class.csv`).
- **Reconciliation of XAI numbers (M4 vs M5):** Both protocols are retained deliberately. Sections 4–6 and `FINAL_*.csv` are the **M5 unified clean pipeline** (17 absolute-SHAP columns from `xai_datasets/m5_clean_shap/`, single seed, one consistent explainer across scenarios). M4's `T19_xai_results_PSO_summary.csv` is a **separate 3-seed signed/out-of-fold SHAP study** (`xai_datasets/signed_PSO/`) with per-scenario explainers and hybrid features. Differences in macro-F1 (e.g. `S1_region_30`) come from sign convention, leakage prevention, explainer scope, and seeds, not from inconsistent datasets. Both agree on the core conclusion: SHAP alone does not beat raw features; hybrid features help under hard shifts; SHAP cannot invent an unseen class.
- **Concept-drift scenario check (`T5_S1_concept_drift_check.csv`):** Realized label flips are `15.0 / 30.0 / 45.0%` in train (`18.3 / 31.3 / 45.0%` in hist_test because the region threshold is calibrated on train only), and kNN agreement on changed records drops from `0.97–0.99` to `0.01–0.02`. Raw-feature RF remains strong on `S1_region_*` because the label permutation is a deterministic function of X and is learnable from drifted training labels, not because of a scenario bug.
"""

    from report_m2_section import build_m2_section
    marker = "\n---\n\n## Section 2:"
    assert marker in md, "Section 2 marker not found"
    md = md.replace(marker, "\n" + build_m2_section(TAB) + marker, 1)

    sec = REP / "member2_section.md"
    if sec.exists():
        md += "\n" + sec.read_text(encoding="utf-8")

    (REP / "final_report.md").write_text(md, encoding="utf-8")

    # Build clean DOCX from final_report.md
    doc = Document()
    sec_ = doc.sections[0]
    width = sec_.page_width - sec_.left_margin - sec_.right_margin
    rows = []

    def flush():
        if not rows:
            return
        cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
        cells = [r for r in cells if not all(set(c) <= set("-: ") and c for c in r)]
        tb = doc.add_table(rows=len(cells), cols=len(cells[0]))
        tb.style = "Light Grid Accent 1"
        for i, r in enumerate(cells):
            for j, v in enumerate(r[:len(cells[0])]):
                tb.cell(i, j).text = v
                tb.cell(i, j).paragraphs[0].runs[0].font.size = Pt(7)
        rows.clear()

    for line in md.splitlines():
        s = line.strip().replace("**", "").replace("`", "")
        if s.startswith("|"):
            rows.append(s)
            continue
        flush()
        if not s or s == "---":
            continue
        if s.startswith("!["):
            doc.add_picture(str(ROOT / s[s.index("](") + 2:-1]), width=width)
        elif s.startswith("# "):
            doc.add_heading(s[2:], level=0)
        elif s.startswith("## "):
            doc.add_heading(s[3:], level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:], level=2)
        elif s.startswith("- "):
            doc.add_paragraph(s[2:], style="List Bullet")
        else:
            doc.add_paragraph(s)
    flush()
    doc.save(REP / "final_report.docx")
    print("Generated reports/final_report.md and reports/final_report.docx!")


if __name__ == "__main__":
    main()
