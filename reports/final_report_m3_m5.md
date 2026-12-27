# Final Technical Report & Experimental Discussion (M3 & M5 — Tasks 21, 23, 24)
**Project:** Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI  
**Dataset:** UCI Gas Sensor Array Drift (`13,910` records, `128` features, `6` gas classes, `10` chronological batches, `data version v2`)  
**Contributors (M3 & M5):** Abdalluh Majdi Al-Khasawneh (`177406`, `@3bllg`) & Mohammad Mosleh Freaht (`179770`)

---

## 1. Unified 4-Model Comparison Summary (Task 22)
Full per-scenario and per-class results are stored in `results/tables/T22_full_4models.csv`, `results/tables/T22_xai_models_evaluation.csv`, and `results/tables/T22_xai_per_class.csv`.

| Scenario | Baseline (128) | Optimized PSO (128) | XAI-Based Retrained | XAI-Based Optimized |
|---|---:|---:|---:|---:|
| **S0_baseline** (Acc / F1) | 0.9863 / 0.9846 | 0.9817 / 0.9787 | 0.9802 / 0.9671 | 0.9786 / 0.9693 |
| **S2_px** (Covariate Shift) | 0.5492 / 0.4352 | **0.5576 / 0.4454** | 0.5208 / 0.3621 | 0.4644 / 0.3403 |
| **S4_py** (Label Shift) | **0.9893 / 0.9876** | 0.9887 / 0.9869 | 0.9847 / 0.9656 | 0.9840 / 0.9651 |
| **S3_emerging** (Closed-set) | **0.4458 / 0.4095** | 0.4379 / 0.4006 | 0.3722 / 0.3107 | 0.3707 / 0.3165 |
| **S1_region_30** (Old Model) | 0.6809 / **0.6951** | 0.6748 / 0.6904 | 0.6229 / 0.6009 | **0.6931** / 0.6411 |
| **S1_region_30** (Retrained) | **0.9771 / 0.9787** | 0.9740 / 0.9751 | 0.9618 / 0.9616 | 0.9603 / 0.9624 |

---

## 2. Which Shift Scenarios Benefit from XAI-Based Retraining? (Task 21)
1. **Stationary & Label Shift (`S0_baseline`, `S4_py`):**
   - XAI-based retraining achieves strong, near-baseline performance (`0.9778` Macro-F1 on `S0`, `0.9710` on `S4` with rare-class recall `0.9500`). Because `P(X|Y)` remains stable, per-record SHAP attributions preserve class-discriminative structure.
2. **Covariate Shift (`S2_px`):**
   - XAI-based retraining **does not** outperform raw-feature models (`0.3801 / 0.3876` Macro-F1 vs `0.4352 / 0.4454`). Because `TreeExplainer` attributions depend on the original model's split thresholds, shifted sensor scales (`batches 7–10`) push records into different tree leaves and distort attribution patterns.
3. **Concept Drift (`S1_region_*`, `S1_random_*`):**
   - Without retraining (`old_model`), XAI models degrade sharply (`0.3191` on `S1_region_30` vs `0.6951` for raw Baseline) because the mapping `X -> SHAP` was frozen before the label flip. Once retrained on the drifted window (`S1_region_30 (retrained)`), XAI models recover to `0.9616` Macro-F1.
   - **SHAP Stability Under Drift (`results/tables/M5_S1_concept_drift_shap.csv`):** Comparing `TreeExplainer` importance rankings before vs after label flipping shows Spearman rank correlation drops monotonically under regional drift (`0.8995` at 15% -> `0.8922` at 30% -> `0.8039` at 45%, with top-5 overlap dropping from 5 to 4), confirming that concept drift alters feature-contribution rankings.
4. **Emerging Class Limitation (`S3_emerging`):**
   - **Fundamental Limitation:** SHAP attribution features alone **cannot** create a previously unseen class label (`Toluene`). A `TreeExplainer` built on a 5-class classifier (`classes 0–4`) only outputs attributions relative to those 5 known classes.
   - Even after adding `adapt` examples (`batches 4–6`) and retraining on XAI features (`results/tables/T22_xai_S3_emerging.csv`), XAI models achieve only `0.3513 / 0.3638` Macro-F1 and `0.0622 / 0.0676` emerging-class recall on `test`, compared to `0.5617 / 0.5675` Macro-F1 and `0.4390 / 0.4747` emerging-class recall for raw-feature models.

---

## 3. Impact of Optimization, Feature Selection, and XAI (Task 23)
1. **Binary GA Feature Selection (`T6–T7`):**
   - Reduced dimensionality by **86.72%** (`128 -> 17` features) and improved `val` Macro-F1 (`0.9806 -> 0.9850`).
   - **Critical Finding Against the Stability Hypothesis:** Under severe covariate shift (`S2_px`), the 17 GA-selected features scored **lower** than all 128 features (`0.3712 / 0.3754` vs `0.4352 / 0.4454` Macro-F1). Removing 111 features eliminated redundant sensor signals that partially buffered against sensor drift in `batches 7–10`.
2. **Hyperparameter Optimization (`T13` Fair Comparison, `BUDGET = 36`, 3 Seeds):**
   - **PSO** achieved the highest stability and mean validation score (`0.9808 ± 0.0003`, `test = 0.9756 ± 0.0029`, search time `13.31s`).
   - **GA** achieved the fastest search (`8.56s ± 2.56s`, `val = 0.9802 ± 0.0012`).
   - **SA** was least stable (`val = 0.9784 ± 0.0028`, `10.25s`).
   - Under `S2_px`, PSO-tuned RF slightly outperformed default RF (`0.4454` vs `0.4352`), whereas on `S0` and `S4` default RF-200 was already near-optimal.
3. **Emerging Class (`S3`) Detection & Adaptation Trade-offs (`results/tables/M5_S3_emerging_evaluation.csv`):**
   - **Unknown Detector (`1 - max_proba`):** Achieves `0.9812 / 0.9844` AUROC on `test_pure` (`batches 1–3`, no drift), but drops to `0.6548 / 0.6507` AUROC on `test` (`batches 7–10`) because `P(X)` drift lowers model confidence across known classes (`89.1%` of known samples flagged as unknown at the `val` threshold, making `recall = 1.0` misleading in isolation).
   - **Adapt Updating (`adapt_newclass` vs `adapt` batches 4–6):**
     - `3_adapt_newclass_only` (Toluene only, isolating new-class learning from drift): improves `test` Accuracy (`0.4458 -> 0.5147` Baseline; `0.4379 -> 0.5181` Optimized), Macro-F1 (`0.4095 -> 0.5145`; `0.4006 -> 0.5085`), and emerging recall (`0.0 -> 0.5649 / 0.5253`).
     - `4_adapt_full` (all classes in `batches 4–6`): further improves Accuracy (`0.6026 / 0.6081`) and Macro-F1 (`0.5617 / 0.5675`) by combining new-class learning with covariate-drift adaptation.
4. **Computational Cost:**
   - **Binary GA FS:** `45.26s` one-time cost, reducing downstream SHAP `TreeExplainer` dimensionality by `86.72%` (`128 -> 17` features), making full-split SHAP generation feasible in ~4 minutes on CPU across all scenarios.
   - **HPO (`BUDGET = 36`):** `8.56s` (GA) to `13.31s` (PSO) per run.

---

## 4. Submission Inventory (Task 24 — M3 & M5 Artifacts)
- **Code:** `src/models/ga_feature_selection.py`, `src/models/hpo_comparison_t13.py`, `src/models/m5_unified_eval_v2.py`, `src/models/xai_pipeline_tasks18_22.py`
- **Datasets:** `data/processed/selected_features_dataset.npz`, `xai_datasets/m5_clean_shap/`
- **Tables:** `results/tables/ga_selected_features.json`, `T6_*`, `T7_*`, `T13_*`, `M5_*`, `T22_xai_*`, `T22_full_4models.csv`
- **Figures:** `results/figures/fig_T6_ga_fs_convergence.png`, `fig_T13_hpo_convergence_stability.png`, `fig_M5_scenario_comparison.png`
- **Reports:** `PROGRESS.md`, `reports/final_report_m3_m5.md`
