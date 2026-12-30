# Jordan University of Science and Technology
## Optimization Algorithms – Fall 2026/2027
# Final Project Report

**Project Title:** Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI  
**Group Number:** [Insert Group Number]  
**Group Members (5):** [Member 1 Name (ID)], [Member 2 Name (ID)], Abdalluh Majdi Al-Khasawneh (177406), [Member 4 Name (ID)], Mohammad Mosleh Freaht (179770)

---

## 1. Problem Description and Objectives

Machine learning classifiers deployed in real-world environments degrade when data distributions change over time. This project investigates four shift scenarios—Concept Drift $P(Y|X)$, Covariate Shift $P(X)$, Emerging Class (unseen label), and Label Shift $P(Y)$—using the **UCI Gas Sensor Array Drift Dataset** (environmental/chemical sensing domain). The main objectives are to test whether:
1. Optimization-based feature selection (Binary GA) reduces dimensionality while preserving performance.
2. Hyperparameter optimization (PSO, GA, SA) improves accuracy, macro-F1, and robustness under shift.
3. Retraining classifiers on per-record XAI attributions (SHAP) improves adaptation and computational efficiency.

---

## 2. Dataset and Distribution Shift Scenarios

- **Source:** UCI Machine Learning Repository — Gas Sensor Array Drift Dataset (`doi:10.24432/C5RP6W`)
- **Size:** 13,910 records, 128 numerical features (16 chemical sensors × 8 derived features), 6 gas classes (Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene), 10 chronological batches (36 months).
- **Historical / New Split:** Batches 1–3 (historical, 3,275 records) for initial training/validation/test; Batches 7–10 (future, 7,977 records) for shifted evaluation; Batches 4–6 (2,658 records) reserved for `S3` adaptation.

| Scenario | How the shift was created | Evidence / figure |
|---|---|---|
| **Concept drift $P(Y|X)$** (`S1`) | Flipped labels of 15%, 30%, and 45% of records (both targeted region-based and random flips) in historical/shifted splits. | Conditional label comparison & SHAP rank correlation (`M5_S1_concept_drift_shap.csv`: Spearman drops from `0.8995` to `0.8039`). |
| **Covariate shift $P(X)$** (`S2`) | Natural temporal sensor drift between early batches (1–3) and later batches (7–10). | Feature distribution shift plots (`results/figures/`); macro-F1 drops sharply from `0.9846` to `0.4352`. |
| **Emerging class** (`S3`) | Excluded class 6 (`Toluene`) completely from initial training; introduced it in later test batches (7–10) and adaptation batches (4–6). | Class counts before/after (`Toluene` = 0 in training, 1,287 in batches 7–10). |
| **Label shift $P(Y)$** (`S4`) | Resampled class proportions between historical and test splits while keeping $P(X|Y)$ unchanged. | Class distribution bars (`results/figures/fig_M5_scenario_comparison.png`). |

---

## 3. Key Data Processing Steps

- **Preprocessing:** Extracted all 128 features and labels across 10 batch files, verified zero missing/non-finite values, and preserved original `batch` ordering without inventing synthetic timestamps.
- **Leakage Prevention:** Scalers, feature selection (GA-FS), hyperparameter optimization (PSO/GA/SA), and SHAP explainers were fitted **strictly** on historical training/validation data. Future test data (batches 7–10) and unseen class `Toluene` were held out completely from initial training.
- **Splits:** Stratified historical train/validation/test split from batches 1–3; untouched future evaluation split from batches 7–10 (`655` pure historical test records, `7,977` shifted test records).

---

## 4. Proposed Approach and Implementation Pipeline

```mermaid
flowchart LR
    A["Raw Dataset (10 Batches, 128 Features)"] --> B["Preprocessing & Temporal Split (No Leakage)"]
    B --> C["Binary GA Feature Selection (128 -> 17)"]
    B --> D["Baseline & HPO (PSO / GA / SA)"]
    C --> D
    D --> E["SHAP TreeExplainer -> xai_datasets/"]
    E --> F["XAI Retrained & XAI Optimized Models"]
    F --> G["Evaluation: S0, S1, S2, S3 (Detect + Adapt), S4"]
```

- **Feature Selection (`T6–T7`):** 128-bit Binary GA (`pop_size=24`, `generations=15`, uniform crossover `0.8`, bit-flip mutation `1/128`, elitism `2`), fitness = `val_macro_F1 - 0.05 * (k / 128)`. Reduced features from **128 to 17** (`86.72%` reduction), improving `val_macro_F1` from `0.9806` to `0.9850`.
- **Classification (`T8`):** Evaluated Random Forest, XGBoost, SVM, Logistic Regression, and MLP (`T8_full_comparison.csv`). Random Forest achieved the best overall balance for accuracy, macro-F1, and compatibility with TreeExplainer SHAP.
- **Optimization (`T9–T13`):**
  - Objective: Minimize `1 - val_macro_F1`.
  - Fair HPO comparison (`BUDGET = 36` evaluations × `3` seeds): **PSO** (`val=0.9808±0.0003`, `test=0.9756±0.0029`, `13.31s`), **GA** (`val=0.9802±0.0012`, `test=0.9742±0.0037`, `8.56s`), **SA** (`val=0.9784±0.0028`, `test=0.9726±0.0034`, `10.25s`).
  - Gradient optimizers (`T12`): Compared GD, SGD, and Newton's Method on Logistic Regression, and SGD, Adam, and RMSprop on MLP (`T12_*.csv`).
- **XAI (`T14–T19`):** Used SHAP `TreeExplainer` on the optimized model fitted only on historical training data; saved attribution tables to `xai_datasets/` (including leak-free `xai_datasets/m5_clean_shap/` for `S1` and `S3`). Retrained and re-optimized classifiers directly on SHAP values.
- **Evaluation (`T20–T22`):** Evaluated Baseline (128), Optimized HPO (128), GA-FS Baseline (17), GA-FS+Opt (17), XAI-retrained, and XAI-optimized across `S0`–`S4`, reporting accuracy, macro-F1, and per-class precision/recall.

---

## 5. Experimental Results and Performance Evaluation

### 5.1 Scenario-Specific Macro-F1 Comparison

| Test Scenario | Baseline (128) | Optimized HPO (128) | GA-FS (17) | GA-FS + Opt (17) |
|---|:---:|:---:|:---:|:---:|
| **S0 (Historical Baseline)** | 0.9846 | 0.9787 | 0.9773 | 0.9739 |
| **S2 (Covariate Shift $P(X)$)** | 0.4352 | **0.4454** | 0.3712 | 0.3754 |
| **S4 (Label Shift $P(Y)$)** | 0.9799 | 0.9719 | 0.9764 | 0.9748 |
| **S3 (Emerging Class — Closed)** | 0.4095 | 0.4006 | 0.3399 | 0.3543 |
| **S3 (Emerging Class — Adapt Updated)** | 0.5617 | **0.5675** | 0.4506 | 0.4576 |
| **S1 (Concept Drift 30% — Old Model)** | 0.6951 | 0.6904 | 0.6874 | 0.6841 |
| **S1 (Concept Drift 30% — Retrained)** | **0.9787** | 0.9751 | 0.9738 | 0.9754 |

### 5.2 Selected-Feature Baselines (`T7_fs_baselines.csv`)

| Method | Features | `val` Macro-F1 | `hist_test` Macro-F1 | `S2_px` Macro-F1 |
|---|:---:|:---:|:---:|:---:|
| All 128 Features | 128 | 0.9806 | 0.9846 | 0.4352 |
| GA-FS (17 features) | 17 | **0.9850** | 0.9773 | 0.3712 |
| Top-17 RF Importance | 17 | 0.9780 | 0.9765 | 0.3086 |
| Top-17 Mutual Info | 17 | 0.9733 | 0.9761 | 0.2793 |
| Random-17 (5-seed mean) | 17 | 0.9724 | 0.9725 | **0.3801** |

*Note:* GA-FS (17) outperforms RF, MI, and Random-17 on `hist_test` (`0.9773`), but on `S2_px` (covariate shift) GA-FS (`0.3712`) is slightly below Random-17 (`0.3801`).

### 5.3 Optimizer Comparison (`T13`) & Computational Cost (`T14`)
- **PSO** achieved the highest stability (`val_macro_f1 = 0.9808 ± 0.0003`); **GA** was the fastest (`8.56s ± 2.56s`).
- **SHAP Cost (`T14_shap_cost.csv`):** Reducing `128 -> 17` features reduces output size (`0.51 MB` vs `3.84 MB`) and peak memory (`6.1 MB` vs `10.1 MB`, `0.604×`), **but** is slower per record on this explainer setup (`2.007 ms` vs `0.814 ms`, `2.472×`).

---

## 6. Robustness Analysis and Conclusion

| Scenario | Baseline F1 Drop (vs `S0`) | Proposed (Opt 128) F1 Drop | Conclusion |
|---|:---:|:---:|---|
| **Concept drift (`S1`, 30%)** | `−28.95 pp` (`0.9846 -> 0.6951`) | `−28.83 pp` (`0.9787 -> 0.6904`) | Not improved without retraining; **retraining** restores F1 to `0.9787`. |
| **Covariate shift (`S2`)** | `−54.94 pp` (`0.9846 -> 0.4352`) | `−53.33 pp` (`0.9787 -> 0.4454`) | Slightly improved (`+1.02 pp` absolute F1); GA-FS (17) loses redundancy (`0.3712`). |
| **Emerging class (`S3`)\*** | `−57.51 pp` (closed) / `−42.29 pp` (adapt) | `−57.81 pp` (closed) / `−41.12 pp` (adapt) | Improved only after **explicit adaptation** (`0.5675` vs `0.4006`). |
| **Label shift (`S4`)** | `−0.47 pp` (`0.9846 -> 0.9799`) | `−0.68 pp` (`0.9787 -> 0.9719`) | Both models remain highly robust. |

*\*Emerging class (`S3`) — Unknown Detection vs. Adaptation:*
- On **`test_pure`** (no drift), `Mahalanobis` (`0.9269` AUROC), `kNN` (`0.9176`), and `XAI-optimized` (`0.9651`) detect `Toluene` cleanly with `<7%` false-unknown rate.
- Under **drift (`batches 7–10`)**, distance/confidence detectors suffer `59–81%` false-unknown rates and **`AUROC < 0.5` (worse than random)**: `kNN = 0.2734`, `Mahalanobis = 0.3456`. `Isolation Forest` keeps false-unknown rate low (`0.0746`), **but** achieves **`unknown_recall = 0.0`** (detects zero unknown samples) and `AUROC = 0.5065` (near random, `0.4375 < 0.5` on `batch_7`).
- **Key Limitation:** XAI attribution features alone cannot create an unseen class label; explicit labeled examples and model updating are required.

### References
1. Vergara, A., et al. (2012). *Chemical gas sensor drift compensation using classifier ensembles.* Sensors and Actuators B: Chemical, 166–167, 320–329. (`doi:10.24432/C5RP6W`)
2. Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
