# Final Unified Project Report — Optimization Algorithms (Fall 2026)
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

### Section 1b: Statistical Rigor and Controlled Shift Scenarios (Member 2)
*(generated from `results/tables/FINAL_m2_scenario_ci.csv`, `T5_S4_seeds*.csv`, `T5_S1_random_seeds*.csv`, `S2b_*.csv`, `S2c_*.csv`, `T13_params_table.csv`; code: `notebooks/member2_final_upgrades.ipynb`)*

- **Scenario file integrity (`T5_S1_recompute_diff.csv`, `data/scenarios/scenarios_freeze.json`):** the saved `S1_region_*` labels were re-computed independently (PC1 of the training split, threshold from the training split only, deterministic `numpy.linalg.eigh`); the number of records that differ from `scenarios.npz` is `0` for 15/30/45%. The file is hashed (SHA-256) and treated as canonical for every downstream result.
- **One definition of "Optimized":** every final table uses the PSO model of the fair T13 comparison (`T13_hpo_best_models.json`: `{"n_estimators": 164, "max_depth": 29, "min_samples_split": 9, "min_samples_leaf": 2, "max_features": 0.1054, "class_weight": null}`). An earlier, different PSO run (`T9_best_params.json`) had produced a competing S2 value (`0.4235` vs `0.4454`).
- **Bootstrap 95% confidence intervals (1,000 resamples of the unique test records, so the duplicated rows of S4 are not counted as independent; rare-class recall resampled within the rare class):**

| Scenario | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | Rare recall [95% CI] | n_rare |
| --- | --- | --- | --- | --- | --- |
| S0_baseline | Baseline | 0.988 [0.979, 0.995] | 0.985 [0.968, 0.996] | 1.000 [1.000, 1.000] | 16 |
| S0_baseline | Optimized (PSO) | 0.982 [0.971, 0.991] | 0.979 [0.962, 0.991] | 1.000 [1.000, 1.000] | 16 |
| S2_px | Baseline | 0.549 [0.535, 0.564] | 0.435 [0.423, 0.447] | 0.000 [0.000, 0.000] | 114 |
| S2_px | Optimized (PSO) | 0.558 [0.543, 0.572] | 0.445 [0.434, 0.457] | 0.000 [0.000, 0.000] | 114 |
| S4_py | Baseline | 0.989 [0.978, 0.999] | 0.988 [0.975, 0.999] | 1.000 [1.000, 1.000] | 60 |
| S4_py | Optimized (PSO) | 0.988 [0.976, 0.998] | 0.985 [0.972, 0.997] | 0.983 [0.944, 1.000] | 60 |
| S3_emerging (test, batches 7-10) | Baseline | 0.446 [0.434, 0.457] | 0.409 [0.400, 0.419] | 0.000 [0.000, 0.000] | 1287 |
| S3_emerging (test, batches 7-10) | Optimized (PSO) | 0.438 [0.427, 0.448] | 0.401 [0.391, 0.410] | 0.000 [0.000, 0.000] | 1287 |
| S1_region_30 (old_model) | Baseline | 0.681 [0.647, 0.718] | 0.695 [0.660, 0.731] | 0.267 [0.150, 0.383] | 60 |
| S1_region_30 (old_model) | Optimized (PSO) | 0.675 [0.641, 0.713] | 0.690 [0.655, 0.726] | 0.267 [0.150, 0.383] | 60 |
| S1_region_30 (retrained) | Baseline | 0.977 [0.965, 0.988] | 0.979 [0.966, 0.989] | 1.000 [1.000, 1.000] | 60 |
| S1_region_30 (retrained) | Optimized (PSO) | 0.974 [0.960, 0.985] | 0.975 [0.961, 0.986] | 1.000 [1.000, 1.000] | 60 |

  For `6` of `6` scenario/variant pairs the Baseline and Optimized macro-F1 intervals overlap, so the differences between tuned and default Random Forests are **not statistically distinguishable** at this sample size. XAI rows are reported by Member 5 (`FINAL_table2_scenarios.csv`) without intervals because their predictions are not stored.

- **Multi-seed stability (5 seeds, `T5_S4_seeds_summary.csv`):** the S4 label-shift result does not depend on one resampling seed:

| model | accuracy (mean ± std) | macro-F1 (mean ± std) |
| --- | --- | --- |
| Baseline | 0.9799 ± 0.0057 | 0.9709 ± 0.0070 |
| Optimized | 0.9776 ± 0.0047 | 0.9646 ± 0.0048 |

  For `S1_random_45` (Baseline RF, 5 flip seeds) macro-F1 is `0.492 ± 0.011` for the old model and `0.441 ± 0.014` after re-training on the drifted labels: re-training on random label noise does not recover performance (it is even lower), unlike the deterministic regional drift.

- **Controlled covariate-shift scenarios (`S2b`, `S2c`; built from `hist_test` only, models trained once on clean `train`):**
  - **S2b (selection shift):** records are drawn with probability proportional to `exp(beta * z)`, where `z` is the rank-normalised first principal component of the training data. Selection depends on `X` only, so `P(Y|X)` is unchanged by construction and the data stay inside the training support (30 draws per beta).

| beta | mean shift (train SD) | class JSD | domain AUC | Baseline-128 F1 | Optimized-128 F1 | GA-17 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.003 | 0.003 | 0.506 | 0.986 | 0.98 | 0.981 |
| 0.5 | 0.433 | 0.01 | 0.519 | 0.986 | 0.983 | 0.981 |
| 1.0 | 0.707 | 0.027 | 0.609 | 0.991 | 0.988 | 0.984 |
| 1.5 | 0.835 | 0.038 | 0.651 | 0.992 | 0.989 | 0.988 |
| 2.0 | 0.924 | 0.053 | 0.702 | 0.994 | 0.989 | 0.989 |

  - **S2c (translation shift):** a fixed `±1` vector on a random half of the features, scaled by `delta` training standard deviations, is added to every record (10 random vectors); labels are unchanged and the data move **outside** the training support.

| delta (train SD) | Baseline-128 F1 | Optimized-128 F1 | GA-17 F1 |
| --- | --- | --- | --- |
| 0.0 | 0.985 | 0.979 | 0.977 |
| 0.25 | 0.971 | 0.967 | 0.901 |
| 0.5 | 0.92 | 0.917 | 0.786 |
| 1.0 | 0.719 | 0.727 | 0.633 |
| 1.5 | 0.637 | 0.656 | 0.54 |
| 2.0 | 0.588 | 0.614 | 0.49 |
| 3.0 | 0.562 | 0.577 | 0.422 |

  **Reading.** Under strict covariate shift that stays inside the support (S2b) the Baseline macro-F1 remains between `0.986` and `0.994`; at the tested strengths a change in the density of `X` alone does not explain the collapse observed on batches 7–10 (macro-F1 `0.4352`). Performance degrades only when the data leave the training support (S2c): the Baseline falls from `0.985` to `0.719` at `delta = 1` and `0.589` at `delta = 2`, and the GA-selected 17-feature model degrades faster (`0.786` vs `0.920` at `delta = 0.5`), which gives a mechanistic reason for the drop of GA-FS on `S2_px`: with fewer features each shifted feature carries more weight. The largest Optimized-minus-Baseline difference under S2c (`0.026`) is smaller than the mean spread across offset vectors (`0.080`), so tuning does not change the picture. The real drift level (macro-F1 `0.435`) is reached by the Baseline at: never within the tested range (`delta` up to 3); by the GA-17 model at: `delta = 3`. Real sensor drift is structured and class-dependent, so S2c is a controlled approximation of the shift, not a replica.

- **Optimizer settings (T12–T13; `T13_params_table.csv`, built from the result files and source code):** the Random-Forest search space shared by PSO, SA and GA is `{"n_estimators": [50, 250], "max_depth": [3, 40], "min_samples_split": [2, 20], "min_samples_leaf": [1, 10], "max_features": [0.03, 0.3]}; class_weight in {None, balanced}`.

| Optimizer | Parameter | Settings / range tried | Selected | Budget |
| --- | --- | --- | --- | --- |
| GD | learning rate = factor/L | factor in [0.5, 1.0, 4.0, 8.0, 16.0, 32.0, 64.0] | lr=1.0757 (32.0/L) | 200 data passes |
| SGD | learning rate = factor/L | factor in [0.05, 0.25, 1.0, 2.0, 4.0, 8.0] | lr=0.0336 (1.0/L), batch=16 | 200 data passes, 5 seeds |
| SGD | mini-batch size | [16, 64, 256] | lr=0.0336 (1.0/L), batch=16 | 200 data passes, 5 seeds |
| Newton | step damping | [0.1, 0.5, 1.0] + backtracking line search | damping=1.0 | 200 data passes (early stop at gap < 1e-10) |
| SGD | learning rate | [0.001, 0.01]; momentum 0.9; batch 64 | 0.01 | 40 epochs, 10 seeds |
| Adam | learning rate | [0.001, 0.01]; beta=(0.9, 0.999); batch 64 | 0.01 | 40 epochs, 10 seeds |
| RMSprop | learning rate | [0.001, 0.01]; rho=0.9; batch 64 | 0.001 | 40 epochs, 10 seeds |
| PSO | algorithm settings | {"n_particles": 6, "w": 0.7, "c1": 1.5, "c2": 1.5, "vmax": 0.3} | 164 trees, depth 29, split 9, leaf 2, max_features 0.1054, class_weight None | 36 evaluations |
| SA | algorithm settings | {"T0": 0.01, "Tend": 0.0005, "sigma": 0.15} | 216 trees, depth 34, split 2, leaf 5, max_features 0.1372, class_weight None | 36 evaluations |
| GA | algorithm settings | {"pop_size": 6, "cx_prob": 0.8, "mut_prob": 0.25, "mut_sigma": 0.15} | 193 trees, depth 27, split 9, leaf 2, max_features 0.1601, class_weight None | 36 evaluations |
| GA | settings | {"POP_SIZE": 24, "GENERATIONS": 15, "TOURNAMENT_K": 3, "CROSSOVER_PROB": 0.8, "ELITISM": 2, "LAMBDA_PENALTY": 0.05, "MUTATION_PROB": "1/128"} | 17 of 128 features | 360 chromosomes (cached) |

---

## Section 2: Optimization-Based Feature Selection (Member 3, Tasks 6–7)
- **Binary GA Formulation:** 128-bit binary chromosome with `Fitness = val_macro_F1 - λ * (k / 128)` (`λ = 0.05`, `pop_size = 24`, `generations = 15`). Reduced dimensionality by **86.72%** (`128 -> 17` features, `val_macro_f1`: `0.9806 -> 0.9850`).
- **T7 Sensor & Feature-Type Justification:** The 17 selected features span 11 of 16 sensors (`S05`: 3, `S01/S03/S07/S11`: 2 each, `S02/S04/S06/S08/S09/S12`: 1 each) and cover diverse temporal dynamics (`{'absdR': 4, 'EMAi_0.1': 3, 'dR': 3, 'EMAd_0.001': 3, 'EMAi_0.01': 2, 'EMAi_0.001': 2}`), capturing both steady-state (`dR`, `absdR`) and transient exponential moving averages (`EMAi`, `EMAd`).
- **5-Seed GA-FS Stability (`T6_ga_fs_seeds.csv`):** Mean pairwise Jaccard similarity = `0.0782`, reflecting high feature redundancy across the 16-sensor array (multiple compact subsets achieve ~`0.98` F1).

| seed | n_features | val_macro_f1 | hist_test_macro_f1 | seconds | selected_idx |
| --- | --- | --- | --- | --- | --- |
| 42 | 15 | 0.9812 | 0.9729 | 19.01 | [4, 27, 30, 36, 49, 51, 59, 68, 82, 97, 101, 106, 108, 122, 124] |
| 0 | 18 | 0.9837 | 0.9828 | 18.44 | [11, 13, 18, 24, 25, 34, 39, 47, 57, 65, 74, 79, 83, 89, 90, 108, 116, 120] |
| 1 | 21 | 0.9822 | 0.9783 | 18.69 | [21, 26, 35, 43, 49, 50, 53, 57, 62, 65, 66, 88, 94, 97, 102, 107, 111, 112, 114, 118, 126] |
| 7 | 23 | 0.9811 | 0.9813 | 15.1 | [1, 6, 9, 23, 24, 32, 37, 46, 49, 51, 52, 54, 67, 74, 78, 79, 80, 86, 90, 96, 99, 114, 124] |
| 99 | 14 | 0.988 | 0.9773 | 18.87 | [1, 17, 20, 37, 45, 54, 57, 62, 67, 71, 79, 80, 115, 124] |
| mean±std | 18.2±3.8 | 0.9832±0.0029 | 0.9785±0.0038 | 18.02±1.65 | mean_pairwise_jaccard=0.0782 |

### T7 Comparison Against Feature Selection Baselines (`T7_fs_baselines.csv`)
GA-FS (17) outperforms Top-17 RF Importance, Top-17 Mutual Information, and Random-17 on `hist_test` (`0.9773` vs `0.9765`, `0.9761`, `0.9725`). On `S2_px` (covariate shift), GA-FS (`0.3712`) outperforms RF (`0.3086`) and MI (`0.2793`), but is slightly below Random-17 (`0.3801`).

| method | n_features | val_macro_f1 | hist_test_macro_f1 | S2_px_macro_f1 |
| --- | --- | --- | --- | --- |
| All 128 Features | 128 | 0.9806 | 0.9846 | 0.4352 |
| GA-FS (17 features) | 17 | 0.985 | 0.9773 | 0.3712 |
| Top-17 RF Importance | 17 | 0.978 | 0.9765 | 0.3086 |
| Top-17 Mutual Info | 17 | 0.9733 | 0.9761 | 0.2793 |
| Random-17 (5-seed mean) | 17 | 0.9724 | 0.9725 | 0.3801 |

### T6 Lambda Sensitivity (`T6_lambda.csv`) & Time-Aware GA-FS (`T6_time_aware.csv`)
| lambda | n_features | val_macro_f1 | hist_test_macro_f1 | S2_px_macro_f1 | seconds |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 62.0 | 0.9826 | 0.9828 | 0.4084 | 20.75 |
| 0.01 | 41.0 | 0.9826 | 0.9799 | 0.3586 | 20.15 |
| 0.05 | 15.0 | 0.9812 | 0.9729 | 0.4336 | 19.09 |
| 0.1 | 15.0 | 0.9805 | 0.9762 | 0.3597 | 18.36 |

| mode | n_features | val_macro_f1 | hist_test_macro_f1 | S2_px_macro_f1 |
| --- | --- | --- | --- | --- |
| Random Stratified (train/val in batches 1-3) | 17 | 0.985 | 0.9773 | 0.3712 |
| Time-Aware (train batches 1-2, val batch 3) | 25 | 0.9419 | 0.9809 | 0.402 |

---

## Section 3: Hyperparameter Optimization & Gradient Optimizers (Members 1, 2, 3, Tasks 8–13)
- **Classifier Selection (`T8`):** Random Forest (`0.9831` 5-fold CV Macro-F1) selected for fast, exact `TreeSHAP`.
- **Gradient Optimizers (`T12`):** GD, SGD, and Newton's Method on Logistic Regression, plus SGD, Adam, and RMSprop on NumPy MLP (`T12_*.csv`).
- **Fair Metaheuristic Comparison (`T13`, Budget = 36):**
  - 3-seed summary (`T13_hpo_fair_comparison_summary.csv`):

| algorithm | val_macro_f1_mean | val_macro_f1_std | hist_test_accuracy_mean | hist_test_accuracy_std | hist_test_macro_f1_mean | hist_test_macro_f1_std | total_seconds_mean | total_seconds_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GA | 0.9802 | 0.0012 | 0.9796 | 0.0049 | 0.9742 | 0.0037 | 8.56 | 2.5557 |
| PSO | 0.9808 | 0.0003 | 0.9786 | 0.0031 | 0.9756 | 0.0029 | 13.3133 | 1.695 |
| SA | 0.9784 | 0.0028 | 0.975 | 0.0032 | 0.9726 | 0.0034 | 10.2533 | 3.3564 |

  - 5-seed drift evaluation (`T13_drift_eval.csv` on `S0`, `S2_px`, `S3_emerging`):

| algorithm | val_macro_f1_mean | val_macro_f1_std | hist_test_macro_f1_mean | hist_test_macro_f1_std | S2_px_macro_f1_mean | S2_px_macro_f1_std | S3_emerging_macro_f1_mean | S3_emerging_macro_f1_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GA | 0.9797 | 0.0023 | 0.9721 | 0.0071 | 0.4123 | 0.0162 | 0.3972 | 0.0145 |
| PSO | 0.9808 | 0.0002 | 0.9757 | 0.0027 | 0.413 | 0.0204 | 0.3967 | 0.0204 |
| SA | 0.9788 | 0.0047 | 0.9722 | 0.0069 | 0.4424 | 0.0289 | 0.4253 | 0.0272 |

---

## Section 4: XAI-Based Feature Analysis & Retraining (Members 4 & 5, Tasks 14–20)
- **Signed SHAP Extraction (`T14–T17`):** `TreeExplainer` applied using the PSO-optimized RF model without `y_test` leakage. Leak-free `S1_*`, `S3_emerging`, and `S4_py` SHAP tables are stored in `xai_datasets/m5_clean_shap/`.
- **Concept Drift SHAP Analysis (`M5_S1_concept_drift_shap.csv`):** Under regional concept drift (`S1_region_*`), Spearman rank correlation of mean `|SHAP|` feature importance vs `S0` drops monotonically (`0.8995 -> 0.8922 -> 0.8039`), confirming that `P(Y|X)` drift alters feature-contribution rankings.

| scenario | spearman_rho_vs_S0 | p_value | top5_overlap_count | s1_top1_feature |
| --- | --- | --- | --- | --- |
| S1_region_15 | 0.8995 | 1e-06 | 5 | shap_S01_EMAi_0.1 |
| S1_region_30 | 0.8922 | 1e-06 | 4 | shap_S01_EMAi_0.1 |
| S1_region_45 | 0.8039 | 0.000101 | 4 | shap_S01_EMAi_0.1 |
| S1_random_15 | 0.9779 | 0.0 | 5 | shap_S01_EMAi_0.1 |
| S1_random_30 | 0.9534 | 0.0 | 5 | shap_S01_EMAi_0.1 |
| S1_random_45 | 0.9485 | 0.0 | 5 | shap_S01_EMAi_0.1 |

---

## Section 5: Unified Experimental Results & Emerging Class Detection (Member 5, Tasks 20, 22)
### Table 1: Overall Model Comparison on Stationary Baseline (`FINAL_table1.csv`)
| Model | Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| Original model (Baseline) | 0.9878 | 0.9822 | 0.9875 | 0.9846 |
| Optimized model (PSO) | 0.9817 | 0.9769 | 0.9812 | 0.9787 |
| XAI-based retrained model | 0.9802 | 0.9748 | 0.9605 | 0.9671 |
| XAI-based optimized model | 0.9786 | 0.9825 | 0.9583 | 0.9693 |

### Table 2: Scenario-Specific Evaluation Across Key Scenarios (`FINAL_table2_scenarios.csv`)
| Scenario | Model | Accuracy | Precision | Recall | Macro-F1 | Rare/emerging-class recall |
| --- | --- | --- | --- | --- | --- | --- |
| S0_baseline | Baseline | 0.9878 | 0.9822 | 0.9875 | 0.9846 | 1.0 |
| S0_baseline | Optimized | 0.9817 | 0.9769 | 0.9812 | 0.9787 | 1.0 |
| S2_px | Baseline | 0.5492 | 0.4608 | 0.4488 | 0.4352 | 0.0 |
| S2_px | Optimized | 0.5576 | 0.4628 | 0.4611 | 0.4454 | 0.0 |
| S4_py | Baseline | 0.9893 | 0.9818 | 0.9943 | 0.9876 | 1.0 |
| S4_py | Optimized | 0.988 | 0.9813 | 0.9904 | 0.9854 | 0.9833 |
| S3_emerging | Baseline | 0.4458 | 0.4235 | 0.4458 | 0.4095 | 0.0 |
| S3_emerging | Optimized | 0.4379 | 0.4191 | 0.4384 | 0.4006 | 0.0 |
| S1_region_30 (old_model) | Baseline | 0.6809 | 0.7683 | 0.6936 | 0.6951 | 0.2667 |
| S1_region_30 (retrained) | Baseline | 0.9771 | 0.9789 | 0.9789 | 0.9787 | 1.0 |
| S1_region_30 (old_model) | Optimized | 0.6748 | 0.7652 | 0.6869 | 0.6904 | 0.2667 |
| S1_region_30 (retrained) | Optimized | 0.974 | 0.9754 | 0.9755 | 0.9751 | 1.0 |
| S0_baseline | XAI-based retrained | 0.9802 | 0.9748 | 0.9605 | 0.9671 | 0.875 |
| S0_baseline | XAI-based optimized | 0.9786 | 0.9825 | 0.9583 | 0.9693 | 0.875 |
| S2_px | XAI-based retrained | 0.5208 | 0.4174 | 0.38 | 0.3621 | 0.0 |
| S2_px | XAI-based optimized | 0.4644 | 0.4509 | 0.3528 | 0.3403 | 0.0175 |
| S4_py | XAI-based retrained | 0.9847 | 0.9804 | 0.9548 | 0.9656 | 0.9333 |
| S4_py | XAI-based optimized | 0.984 | 0.9822 | 0.952 | 0.9651 | 0.9167 |
| S3_emerging | XAI-based retrained | 0.3722 | 0.3428 | 0.3714 | 0.3107 | 0.0 |
| S3_emerging | XAI-based optimized | 0.3707 | 0.3715 | 0.3702 | 0.3165 | 0.0 |
| S1_region_30 (old_model) | XAI-based retrained | 0.6229 | 0.7283 | 0.6141 | 0.6009 | 0.15 |
| S1_region_30 (old_model) | XAI-based optimized | 0.6931 | 0.7537 | 0.6675 | 0.6411 | 0.1333 |
| S1_region_30 (retrained) | XAI-based retrained | 0.9618 | 0.968 | 0.9567 | 0.9616 | 0.9333 |
| S1_region_30 (retrained) | XAI-based optimized | 0.9603 | 0.971 | 0.9559 | 0.9624 | 0.95 |

### 5-Seed Mean ± Std & 95% Bootstrap CI for Rare/Emerging Recall (`FINAL_with_ci.csv`)
| scenario | model | accuracy_mean_std | macro_f1_mean_std | rare_recall_mean_std | rare_recall_95ci |
| --- | --- | --- | --- | --- | --- |
| S0_baseline | Baseline (128) | 0.9856±0.0016 | 0.9812±0.0025 | 1.0000±0.0000 | [1.0000, 1.0000] |
| S0_baseline | Optimized (PSO, 128) | 0.9805±0.0011 | 0.9780±0.0009 | 1.0000±0.0000 | [1.0000, 1.0000] |
| S0_baseline | XAI-based retrained | 0.9798±0.0006 | 0.9669±0.0005 | 0.8750±0.0000 | [0.6875, 1.0000] |
| S0_baseline | XAI-based optimized | 0.9780±0.0007 | 0.9663±0.0024 | 0.8750±0.0000 | [0.6875, 1.0000] |
| S2_px | Baseline (128) | 0.5467±0.0054 | 0.4320±0.0053 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S2_px | Optimized (PSO, 128) | 0.5560±0.0078 | 0.4393±0.0084 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S2_px | XAI-based retrained | 0.5144±0.0071 | 0.3613±0.0050 | 0.0105±0.0066 | [0.0000, 0.0000] |
| S2_px | XAI-based optimized | 0.4869±0.0130 | 0.3526±0.0076 | 0.0158±0.0035 | [0.0000, 0.0439] |
| S4_py | Baseline (128) | 0.9888±0.0005 | 0.9869±0.0008 | 0.9967±0.0067 | [1.0000, 1.0000] |
| S4_py | Optimized (PSO, 128) | 0.9869±0.0009 | 0.9838±0.0022 | 0.9900±0.0082 | [0.9500, 1.0000] |
| S4_py | XAI-based retrained | 0.9847±0.0000 | 0.9649±0.0008 | 0.9333±0.0000 | [0.8667, 0.9833] |
| S4_py | XAI-based optimized | 0.9827±0.0016 | 0.9635±0.0016 | 0.9167±0.0000 | [0.8500, 0.9833] |
| S3_emerging | Baseline (128) | 0.4549±0.0129 | 0.4170±0.0125 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S3_emerging | Optimized (PSO, 128) | 0.4531±0.0097 | 0.4158±0.0092 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S3_emerging | XAI-based retrained | 0.3738±0.0021 | 0.3121±0.0019 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S3_emerging | XAI-based optimized | 0.3719±0.0034 | 0.3184±0.0039 | 0.0000±0.0000 | [0.0000, 0.0000] |
| S1_region_30 | Baseline (128) | 0.9780±0.0018 | 0.9786±0.0015 | 1.0000±0.0000 | [1.0000, 1.0000] |
| S1_region_30 | Optimized (PSO, 128) | 0.9747±0.0007 | 0.9753±0.0006 | 1.0000±0.0000 | [1.0000, 1.0000] |
| S1_region_30 | XAI-based retrained | 0.9597±0.0023 | 0.9601±0.0015 | 0.9333±0.0000 | [0.8667, 0.9833] |
| S1_region_30 | XAI-based optimized | 0.9579±0.0028 | 0.9592±0.0026 | 0.9367±0.0067 | [0.9000, 1.0000] |

### Emerging Class (`S3`) Unknown Detection Comparison (`FINAL_emerging.csv`)
| source | method | eval_split | auroc | unknown_recall | false_unknown_rate |
| --- | --- | --- | --- | --- | --- |
| M3 Unsupervised Detector (128 feats) | kNN (k=5 distance) | test_pure (batches 1-3) | 0.9176 | 0.25 | 0.072 |
| M3 Unsupervised Detector (128 feats) | kNN (k=5 distance) | test_all (batches 7-10) | 0.2734 | 0.3209 | 0.6646 |
| M3 Unsupervised Detector (128 feats) | Mahalanobis distance | test_pure (batches 1-3) | 0.9269 | 0.6875 | 0.0689 |
| M3 Unsupervised Detector (128 feats) | Mahalanobis distance | test_all (batches 7-10) | 0.3456 | 0.6581 | 0.8054 |
| M3 Unsupervised Detector (128 feats) | Isolation Forest | test_pure (batches 1-3) | 0.8488 | 0.0625 | 0.0814 |
| M3 Unsupervised Detector (128 feats) | Isolation Forest | test_all (batches 7-10) | 0.5065 | 0.0 | 0.0746 |
| M5 XAI Unknown Detector (T20-i) | XAI-based retrained | test_pure (batches 1-3) | 0.9374 | 0.5625 | 0.0626 |
| M5 XAI Unknown Detector (T20-i) | XAI-based retrained | test_all (batches 7-10) | 0.3946 | 0.7117 | 0.7486 |
| M5 XAI Unknown Detector (T20-i) | XAI-based optimized | test_pure (batches 1-3) | 0.9651 | 0.625 | 0.0595 |
| M5 XAI Unknown Detector (T20-i) | XAI-based optimized | test_all (batches 7-10) | 0.3947 | 0.4305 | 0.5927 |

### Unified Computational Cost (`FINAL_cost.csv`)
| stage | model_or_algo | time_seconds | notes |
| --- | --- | --- | --- |
| Feature Selection (T6 Binary GA, 128->17) | Binary GA (24x15) | 45.26 | 86.72% dimensionality reduction |
| HPO Search (T13, Budget=36, 128 feats) | PSO (3-seed mean) | 13.31 | Best stability (std=0.0003) |
| HPO Search (T13, Budget=36, 128 feats) | GA (3-seed mean) | 8.56 | Fastest search |
| HPO Search (T13, Budget=36, 128 feats) | SA (3-seed mean) | 10.25 | Single-trajectory baseline |
| SHAP Generation (TreeExplainer, 17 feats) | 10 scenarios (all splits) | 250.0 | Reduces SHAP output size/memory (`0.51 MB` vs `3.84 MB`, `6.1 MB` vs `10.1 MB` peak), though `ga_17` is slower per record (`2.007 ms` vs `0.814 ms`, `2.47x`) in `T14_shap_cost.csv` |
| Final Model Training (S0_baseline) | Baseline RF-200 (128) | 0.289 | No HPO overhead |
| Final Model Training (S0_baseline) | Optimized PSO (128) | 0.253 | + PSO search cost |
| Final Model Training (S0_baseline) | GA-FS Baseline (17) | 0.239 | Fastest inference/fit |
| Final Model Training (S0_baseline) | XAI-based retrained (17 SHAP) | 0.242 | + SHAP generation cost |

---

## Section 6: Discussion & Scientific Conclusions (Tasks 21 & 23)
1. **Which Shifts Benefit from XAI Retraining (`T21`):**
   - **Stationary (`S0`) & Label Shift (`S4_py`):** XAI-based retraining achieves near-baseline performance (`0.9671` and `0.9656` Macro-F1; `0.9333` rare recall on `S4_py`), confirming that per-record SHAP attributions preserve class structure when `P(X|Y)` is stable.
   - **Covariate Shift (`S2_px`):** XAI-based retraining **degrades** performance (`0.3621 / 0.3403` Macro-F1 vs `0.4352 / 0.4454` raw), because `TreeExplainer` relies on fixed split thresholds that break under sensor drift (`batches 7–10`).
   - **Concept Drift (`S1`):** Frozen XAI models fail (`0.6009` Macro-F1 on `S1_region_30`), but retraining on the drifted window restores performance (`0.9616` Macro-F1).
   - **Emerging Class (`S3` Limitation):** SHAP values from a 5-class classifier cannot create an unseen 6th class label. On `S3_emerging` (`test`), XAI models reach only `0.3091` Macro-F1 after `adapt_newclass` update vs `0.5145` for raw-feature models.
2. **Impact of Feature Selection, HPO, and Detectors (`T23`):**
   - **GA-FS Stability Hypothesis:** While GA-FS cuts features by `86.72%` (`128 -> 17`) and beats RF/MI/Random-17 baselines on `hist_test`, it drops under `P(X)` shift (`0.3712` vs `0.4352` for all 128 features). Redundant sensors help buffer against covariate drift. Time-aware GA-FS (`batches 1–2 -> 3`, 25 features) partially mitigates this (`0.4020` on `S2_px`).
   - **Unknown Detectors Under Drift:** On `test_pure` (no drift), `Mahalanobis` (`0.9269` AUROC) and `XAI-optimized` (`0.9651` AUROC) detect `Toluene` cleanly with `<7%` false-unknown rate. Under `batches 7–10` drift, distance/confidence detectors suffer `59–81%` false-unknown rates and `AUROC < 0.5` (worse than random: `kNN = 0.2734`, `Mahalanobis = 0.3456`). `Isolation Forest` keeps false-unknown rate at `0.0746`, **but** achieves `unknown_recall = 0.0` (detects zero unknown samples) and `AUROC = 0.5065` (near random, and `0.4375 < 0.5` on `batch_7`).
   - **Pure vs Mixed Adaptation:** Isolating `adapt_newclass` yields `0.5145` Macro-F1 (`0.5649` emerging recall), while full `adapt` (`batches 4–6`) adds drift adaptation to reach `0.5617` Macro-F1.

---

## Section 7: Complementary Member 4 Study & Consistency Note (Tasks 8, 14–21)
Member 4's full model comparison, cost/stability analysis, and 3-seed signed-SHAP study are in `reports/M4_XAI_section.md`, with tables `T8_full_comparison.csv`, `T14_shap_cost.csv`, `T15_stability_by_batch.csv`, `T16_hybrid.csv`, `T19_xai_results_PSO_summary.csv`, and `T20_*.csv`.

### Best Model per Feature Set (`T8_full_comparison.csv`)
| feature_set | n_features | model | val_macro_f1 | hist_test_macro_f1 | fit_seconds |
| --- | --- | --- | --- | --- | --- |
| all_128 | 128 | LogisticRegression | 0.9848 | 0.9764 | 0.21 |
| ga_17 | 17 | RandomForest | 0.985 | 0.9773 | 0.24 |

### SHAP Cost: 128 vs 17 GA Features (`T14_shap_cost.csv`)
| feature_set | explainer | n_features | n_explained_records | fit_seconds | shap_seconds_median | shap_ms_per_record | shap_peak_memory_mb | shap_output_mb | hist_test_macro_f1 | time_vs_128 | memory_vs_128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_128 | PSO | 128 | 655 | 0.26 | 0.53 | 0.814 | 10.1 | 3.84 | 0.9787 | 1.0 | 1.0 |
| ga_17 | PSO | 17 | 655 | 0.22 | 1.31 | 2.007 | 6.1 | 0.51 | 0.9743 | 2.472 | 0.604 |

- **T15 per-batch stability (M4):** Top-5 SHAP features remain 4–5 of 5 across future batches 7–10, while Spearman ρ vs S0 falls from `0.8603` (batch 7) to `0.6201` (batch 9); see `T15_stability_by_batch.csv` and `T15_stability_by_batch.png`.
- **T18–T19 3-seed XAI study (M4):** Signed SHAP with out-of-fold/per-scenario explainers, PSO tuning, and hybrid raw+SHAP features are in `T19_xai_results_PSO_summary.csv` / `T16_hybrid.csv` / `xai_datasets/signed_PSO/` (see `xai_datasets/README.md`). Confidence-based unknown detection failed under covariate drift, but adding 64 labeled Toluene examples recovers >90% Toluene recall (`T20_unknown_detection.csv`, `T20_update_with_new_class.csv`).
- **Reconciliation of XAI numbers (M4 vs M5):** Both protocols are retained deliberately. Sections 4–6 and `FINAL_*.csv` are the **M5 unified clean pipeline** (17 absolute-SHAP columns from `xai_datasets/m5_clean_shap/`, single seed, one consistent explainer across scenarios). M4's `T19_xai_results_PSO_summary.csv` is a **separate 3-seed signed/out-of-fold SHAP study** (`xai_datasets/signed_PSO/`) with per-scenario explainers and hybrid features. Differences in macro-F1 (e.g. `S1_region_30`) come from sign convention, leakage prevention, explainer scope, and seeds, not from inconsistent datasets. Both agree on the core conclusion: SHAP alone does not beat raw features; hybrid features help under hard shifts; SHAP cannot invent an unseen class.
- **Concept-drift scenario check (`T5_S1_concept_drift_check.csv`):** Realized label flips are `15.0 / 30.0 / 45.0%` in train (`18.3 / 31.3 / 45.0%` in hist_test because the region threshold is calibrated on train only), and kNN agreement on changed records drops from `0.97–0.99` to `0.01–0.02`. Raw-feature RF remains strong on `S1_region_*` because the label permutation is a deterministic function of X and is learnable from drifted training labels, not because of a scenario bug.

## Section 8: Gradient Optimizers and the P(X) / P(Y) Scenarios (Member 2, Tasks 5, 12, 13)
### 8.1 GD, SGD and Newton on multinomial logistic regression
All three were written in NumPy and use the same data, loss (cross-entropy with L2 = 0.001), zero initialisation and a budget of 200 data passes. Gradient and Hessian were checked against finite differences. Learning rates are multiples of 1/L, where L bounds the curvature: GD 0.5 to 64; SGD 0.05 to 8 with batch 16, 64, 256 and 5 seeds; Newton damping 1, 0.5, 0.1 and line search. The best setting per method is the one with the smallest final gap to the reference optimum f*.

| Method | Best setting | Final loss gap | Passes to 1e-3 | Seconds (200 passes) | Val macro-F1 | Test macro-F1 | Test accuracy | Test F1 std | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| GD | lr=1.0757 (32.0/L) | 0.01003 | not reached | 0.14 | 0.976 | 0.967 | 0.98 | 0.0 | 1 |
| Newton | damping=1.0 | 0.00000 | 6 | 0.49 | 0.973 | 0.974 | 0.988 | 0.0 | 1 |
| SGD | lr=0.0336 (1.0/L), batch=16 | 0.00086 | 147 | 0.55 | 0.974 | 0.973 | 0.987 | 0.0031 | 5 |

![Loss gap against data passes](results/figures/fig09_gradient_convergence.png)

Newton reached the strict tolerance in the fewest passes and reached the optimum, at the price of building a 774 x 774 Hessian in every pass. SGD also reached the tolerance, but needed many more passes. GD did not reach it with any tested step. Its step of 32/L ends with the smallest gap but oscillates strongly, while 16/L is smooth and ends at 0.022, so 32/L is close to the stability limit. Test macro-F1 differences are small on 655 records, so a lower training loss should not be read as better generalisation. All settings are in T12_gradient_methods_all_settings.csv.

### 8.2 SGD, Adam and RMSprop on a small MLP (128-64-6)
Batch 64, 40 epochs, 10 seeds; learning rate chosen from 0.001 and 0.01 by validation macro-F1.

| Optimizer | lr | Val macro-F1 | Test macro-F1 | Epochs to 0.95 | Seconds |
|---|---|---|---|---|---|
| RMSprop | 0.001 | 0.978 ± 0.005 | 0.976 ± 0.006 | 3.3 | 0.21 |
| Adam | 0.01 | 0.977 ± 0.008 | 0.971 ± 0.010 | 1.9 | 0.26 |
| SGD | 0.01 | 0.974 ± 0.004 | 0.978 ± 0.004 | 2.6 | 0.17 |

The validation differences are about the size of the seed-to-seed spread, so no optimizer is a clear winner.

### 8.3 P(X) and P(Y): class shares, precision and recall
Confidence intervals for these scenarios are in Section 1b. Class shares, precision (P) and recall (R) of the baseline:

| Class | S0_baseline share | S0_baseline P / R | S2_px share | S2_px P / R | S4_py share | S4_py P / R |
|---|---|---|---|---|---|---|
| Ethanol | 0.189 | 0.99 / 0.98 | 0.189 | 0.43 / 0.71 | 0.450 | 1.00 / 0.98 |
| Ethylene | 0.281 | 0.98 / 1.00 | 0.282 | 0.76 / 0.61 | 0.080 | 0.90 / 1.00 |
| Ammonia | 0.122 | 0.99 / 1.00 | 0.122 | 0.32 / 0.54 | 0.300 | 1.00 / 1.00 |
| Acetaldehyde | 0.116 | 1.00 / 0.96 | 0.116 | 0.42 / 0.30 | 0.040 | 1.00 / 1.00 |
| Acetone | 0.267 | 0.99 / 0.99 | 0.268 | 0.84 / 0.53 | 0.100 | 1.00 / 0.99 |
| Toluene | 0.024 | 0.94 / 1.00 | 0.024 | 0.00 / 0.00 | 0.030 | 1.00 / 1.00 |

In S2 the class shares match the historical ones, yet accuracy falls sharply and Toluene recall is zero; PSO tuning on historical validation data does not remove this. S2 uses real later batches, so it also changes P(X|Y) and is not a pure covariate shift. In S4 the shares change while P(X|Y) is preserved and performance stays high. S4 is resampled from the historical test split, so it has few unique records and is a simulation, not a later time period.

### 8.4 Controlled covariate shift
The S2b and S2c tables are in Section 1b.

![Controlled covariate shift](results/figures/fig_S2b_S2c_controlled_shift.png)

A shift that stays inside the training support (S2b) does not lower macro-F1 here. A translation that leaves the support (S2c) does, and the 17-feature GA subset is hurt the most.

### 8.5 Limitations
S1 and S4 are built from historical-period records to isolate one kind of shift, so they are not later unseen records. The XAI old-model rows for S1 in Section 5 use SHAP values produced by a model trained on the drifted labels, so they should not be read as old-model results.
