# Optimization Algorithms Course Project

## 1. Dataset Overview

- **Dataset:** Gas Sensor Array Drift Dataset
- **Source:** UCI Machine Learning Repository
- **Total records:** 13,910
- **Features:** 128 numerical features
- **Classes:** 6
- **Batches:** 10

Each record contains:
- `batch`: Original batch identifier (1–10).
- `label`: Class label (1–6).
- `feature_1` to `feature_128`: Sensor measurements.

## Dataset Background and Temporal Organization

The dataset was collected using an array of 16 chemical gas sensors. Each sensor contributes 8 derived measurements, resulting in 128 numerical features per record.

The six class labels represent the following gases:

| Label | Gas |
|---|---|
| 1 | Ethanol |
| 2 | Ethylene |
| 3 | Ammonia |
| 4 | Acetaldehyde |
| 5 | Acetone |
| 6 | Toluene |

The measurements were collected over a period of 36 months and organized into ten chronological batches. The batches represent groups of measurement months rather than equally sized time intervals.

The dataset does not provide an individual timestamp for every record.
Temporal information is represented by the original batch identifiers
and their associated month IDs. Therefore, batch-level temporal ordering
is preserved without assigning artificial timestamps to individual records.


The original batch-to-month organization is:

| Batch | Original Month IDs |
|---|---|
| 1 | 1, 2 |
| 2 | 3, 4, 8, 9, 10 |
| 3 | 11, 12, 13 |
| 4 | 14, 15 |
| 5 | 16 |
| 6 | 17, 18, 19, 20 |
| 7 | 21 |
| 8 | 22, 23 |
| 9 | 24, 30 |
| 10 | 36 |

Preserving the original batch identifiers is important because the dataset was designed to support research on sensor drift and classification performance over time.

**Official source:** [UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset)

**Dataset DOI:** https://doi.org/10.24432/C5RP6W

## 2. Records per Batch

| Batch | Records |
|---|---:|
| 1 | 445 |
| 2 | 1,244 |
| 3 | 1,586 |
| 4 | 161 |
| 5 | 197 |
| 6 | 2,300 |
| 7 | 3,613 |
| 8 | 294 |
| 9 | 470 |
| 10 | 3,600 |
| **Total** | **13,910** |

## 3. Class Distribution

| Label | Records |
|---|---:|
| 1 | 2,565 |
| 2 | 2,926 |
| 3 | 1,641 |
| 4 | 1,936 |
| 5 | 3,009 |
| 6 | 1,833 |

The dataset has an imbalanced class distribution.

## 4. Data Quality and Preprocessing

The preprocessing pipeline:
1. Loads all ten original batch files.
2. Extracts 128 numerical features and the original class label.
3. Preserves the batch identifier.
4. Validates columns, labels, and feature values.
5. Checks missing and non-finite values.
6. Saves the combined dataset as a CSV file.

Validation results:
- 13,910 records loaded successfully.
- 128 features per record.
- 0 missing values.
- 0 non-finite feature values.
- 0 duplicate rows in the processed CSV.
- 0 constant features.

The original processed CSV is preserved without scaling.

A separate scaling pipeline is implemented in `src/data/apply_scaling.py`:
- Uses `StandardScaler` on the 128 numerical features.
- Fits the scaler on training data only.
- Applies the fitted scaler to both training and test data.
- Preserves the original labels and batch identifiers.
- Saves the fitted scaler as `models/standard_scaler.joblib`.
- Saves scaled datasets under `data/modeling/scaled/`.
- Saves preprocessing details in `reports/preprocessing/scaling_report.json`.

The original `train.csv` and `test.csv` files remain unchanged. The existing Random Forest experiments continue to use the original unscaled datasets.

## 5. Outlier Analysis

Outliers were identified using the IQR 1.5 rule.

Detected values were preserved because statistical outliers are not necessarily incorrect sensor measurements.

## 6. Exploratory Data Analysis

The EDA includes:
- Overall class distribution.
- Number of records per batch.
- Class distribution across batches.
- Feature standard deviation analysis.
- IQR-based outlier analysis.
- Correlation analysis for the first 20 features.

The EDA script automatically regenerates three CSV reports in `reports/`:
- `class_distribution_by_batch.csv`
- `feature_summary.csv`
- `outlier_summary.csv`

Generated figures are stored in `results/figures/`:

| File | Description |
|---|---|
| `class_distribution.png` | Overall class distribution |
| `records_per_batch.png` | Records per batch |
| `class_distribution_by_batch.png` | Classes across batches |
| `top_features_std.png` | Top 15 features by standard deviation |
| `top_features_outliers.png` | Top 15 features by IQR outlier percentage |
| `feature_correlation_heatmap.png` | Correlation heatmap for the first 20 features |

## 7. Project Structure

```text
data/
  raw/gas_sensor_drift/Dataset/
  processed/gas_sensor_drift_all_batches.csv
  modeling/
    train.csv
    test.csv
    scaled/
      train_scaled.csv
      test_scaled.csv
src/data/
  preprocessing.py
  eda.py
  apply_scaling.py
reports/
  preprocessing/
    scaling_report.json
  class_distribution_by_batch.csv
  feature_summary.csv
  outlier_summary.csv
results/figures/
notebooks/
models/
  standard_scaler.joblib
main.py
requirements.txt
README.md
```

## 8. Installation and Execution

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run preprocessing:

```bash
python src/data/preprocessing.py
```

Run the scaling pipeline:

```bash
python src/data/apply_scaling.py
```

Generate EDA figures:

```bash
python src/data/eda.py
```

## 9. Handoff Notes

Original batches, labels, and feature values are preserved.

Temporal splitting, drift scenario construction, and emerging-class experiments are left for the next project stage.

Scalers must be fitted using training data only to avoid data leakage.

## 10. Temporal Feature Drift Analysis

A temporal comparison was performed between historical batches (1-5)
and future batches (6-10).

The analysis compared feature means within each class to reduce the
effect of differences in class proportions between the two periods.

For each class and feature, the absolute pooled standardized mean
difference was calculated:

\[
SMD = \frac{|\mu_{future} - \mu_{historical}|}
{SD_{pooled}}
\]

The results indicate measurable within-class feature changes:

| Class | Features with SMD >= 0.5 | Features with SMD >= 1.0 | Mean SMD |
|---|---:|---:|---:|
| 1 | 83 | 32 | 0.7122 |
| 2 | 70 | 12 | 0.5736 |
| 3 | 36 | 9 | 0.4011 |
| 4 | 113 | 96 | 1.3014 |
| 5 | 35 | 13 | 0.4076 |
| 6 | 116 | 77 | 1.8880 |

Class 4 shows substantial feature changes, while Class 6 has the
largest mean shift. However, Class 6 has only 79 historical records,
so its estimates should be interpreted cautiously.

These results provide evidence of temporal changes in feature means
within classes. They do not, by themselves, prove a complete
distribution shift or concept drift.

Detailed results for all 768 class-feature combinations are stored in:

`reports/scenarios/within_class_feature_shift.csv`

## 11. Class Distribution Shift (P(Y))

The class distributions of historical batches (1-5) and future
batches (6-10) were compared to investigate prior probability shift.

The comparison revealed changes in class proportions:

| Class | Historical % | Future % | Change (percentage points) |
|---|---:|---:|---:|
| 1 | 19.57 | 18.04 | -1.53 |
| 2 | 27.66 | 18.69 | -8.97 |
| 3 | 11.86 | 11.77 | -0.09 |
| 4 | 12.52 | 14.41 | +1.89 |
| 5 | 26.20 | 20.02 | -6.19 |
| 6 | 2.17 | 17.07 | +14.89 |

The most notable change is the increase in Class 6 from 2.17%
to 17.07% of the records.

These observations provide evidence of a temporal change in
the class prior distribution, consistent with prior probability
shift (P(Y) shift).

Detailed counts and percentages are stored in:

`reports/scenarios/class_distribution_shift.csv`


## 12. T8 — Compact Classifier Selection

Five classifiers were evaluated using 5-fold stratified
cross-validation on the historical training window.

| Model | CV Macro-F1 |
|---|---:|
| MLP(64) | 0.9914 |
| Logistic Regression | 0.9905 |
| Random Forest | 0.9831 |
| kNN(5) | 0.9819 |
| SVM-RBF | 0.9673 |

Random Forest was retained as the working classifier for
the PSO and SA optimization pipeline. The full model
comparison is owned by Member 4.

Results: `results/tables/T8_model_comparison_compact.csv`.

## 13. Random Forest Hyperparameter Optimization

Three configurations were evaluated using the same training
and validation split:

- Baseline Random Forest
- PSO-optimized Random Forest
- SA-optimized Random Forest

Both PSO and SA used a budget of 40 objective evaluations.
Macro F1 was used as the optimization objective.

### Final Test Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline | 0.987620 | 0.984842 |
| PSO | 0.983494 | 0.973331 |
| SA | 0.983494 | 0.971611 |

The Baseline Random Forest achieved the best performance
on the held-out test set.

Although SA achieved a slightly higher validation score,
this improvement did not generalize to the test set.
Therefore, the baseline configuration was retained as
the best-performing model.

Detailed results are available in `reports/modeling/`.


## 14. Genetic Algorithm (GA) & Unified Cross-Scenario Evaluation (M3 & M5)

**Contributors (M3 & M5):**
- **Abdalluh Majdi Al-Khasawneh** | ID: `177406`
- **Mohammad Mosleh Freaht** | ID: `179770`

### Genetic Algorithm Optimization (M3)
A Genetic Algorithm optimizer (`src/models/ga_optimizer.py`) was implemented using the exact same search space, `Macro F1` objective (`src/models/objective.py`), and 40-evaluation budget as PSO and SA:
- **Population & Generations:** 8 individuals across 1 initial + 4 evolved generations ($8 \times 5 = 40$ evaluations).
- **Genetic Operators:** Tournament selection ($k=3$), uniform crossover ($p_c = 0.8$), random resetting mutation ($p_m = 0.25$), and elitism (top 2 individuals preserved per generation).
- **Best Validation Macro F1:** `0.994457` (achieved in Generation 4).
- **Best Hyperparameters:** `n_estimators=150`, `max_depth=None`, `min_samples_split=8`, `min_samples_leaf=4`, `max_features="sqrt"`.

### Unified Cross-Scenario Evaluation (M5)
A standalone unified evaluation pipeline (`src/models/unified_evaluation.py`) benchmarked all four models (`Baseline`, `PSO`, `SA`, `GA`) across standard and drift scenarios (`reports/modeling/m5_unified_comparison.csv`):

| Scenario | Model | Accuracy | Macro F1 | Weighted F1 | Train Time (s) |
|---|---|---:|---:|---:|---:|
| Standard Test Split | Baseline | 0.987620 | 0.984447 | 0.987625 | 4.0730 |
| Standard Test Split | PSO | 0.986245 | 0.979253 | 0.986304 | 3.9127 |
| Standard Test Split | SA | 0.983494 | 0.970997 | 0.983428 | 17.0270 |
| Standard Test Split | GA | 0.986245 | 0.979253 | 0.986304 | 1.9493 |
| Temporal Drift (Batches 1-5 → 6-10) | Baseline | 0.516201 | 0.463218 | 0.481485 | 4.9894 |
| Temporal Drift (Batches 1-5 → 6-10) | PSO | 0.488567 | 0.442800 | 0.460412 | 4.9347 |
| Temporal Drift (Batches 1-5 → 6-10) | SA | 0.429114 | 0.390988 | 0.411768 | 22.3011 |
| Temporal Drift (Batches 1-5 → 6-10) | GA | 0.484577 | 0.440098 | 0.457963 | 2.4194 |
| P(X) Feature Shift | Baseline | 0.627030 | 0.484568 | 0.625958 | 4.8900 |
| P(X) Feature Shift | PSO | 0.590421 | 0.462025 | 0.597533 | 4.9050 |
| P(X) Feature Shift | SA | 0.528214 | 0.405527 | 0.541781 | 22.5484 |
| P(X) Feature Shift | GA | 0.590146 | 0.461352 | 0.598039 | 2.4117 |

**Key Finding:** GA matched PSO's held-out test performance (`0.986245` accuracy, `0.979253` Macro F1) and significantly outperformed SA across all drift scenarios while cutting training time roughly in half compared to PSO and Baseline (`1.95s` vs. `3.91s` and `4.07s`).

## 15. Updated Results (Data Version v2) for M3 & M5
- **T6 Binary GA Feature Selection:** Reduced 128 features to 17 (86.7% reduction, val macro-F1 improved from 0.9806 to 0.9850).
- **T13 Fair HPO:** Multi-seed evaluation (36 budget) comparing GA, PSO, SA on standard search space.
- **M5 Emerging & Unified Evaluation:** Evaluated across all 4 scenarios with S3 two-stage detection and adaptation. Detailed artifacts in `results/tables/` and `results/figures/`.
## 16. T11 Scenario Evaluation — Notebook Experiment

A separate Notebook experiment was used to evaluate the Baseline,
PSO-optimized, and SA-optimized Random Forest models across the
historical test window and the four distribution-shift scenarios.

This experiment must be distinguished from the 40-evaluation
PSO/SA experiment documented in Section 13.

### Hyperparameter Search Configuration

- Optimization objective: validation Macro-F1.
- Random seed: 42.
- Search budget: 36 objective evaluations per optimizer.
- PSO: 6 particles and 6 generations.
- SA: one initial solution and 35 candidate evaluations.
- All 128 features were used.
- PSO achieved validation Macro-F1 of 0.982186.
- SA achieved validation Macro-F1 of 0.964019.
- PSO was selected based on validation performance.

The selected parameters are stored in
`results/tables/T9_best_params.json`, and the search history is
stored in `results/tables/T9_hpo_history.csv`.

### Scenario Evaluation

The T11 evaluation covers:

1. **S1 — Label-drift scenarios:** Random and region-based label
   changes at 15%, 30%, and 45%. Region-based scenarios include
   evaluation with the old model and after retraining on drifted
   labels.
2. **S2 — Covariate shift P(X):** Evaluation on future data with
   changed feature distribution.
3. **S3 — Emerging class:** Toluene (class ID 5 in the Notebook's
   zero-based labels; Class 6 in the dataset description) was
   excluded from training and validation. The model was evaluated
   on future batches 7–10 and a pure historical test set.
   This is a simulated emerging-class experiment, not a claim that
   Toluene first appeared historically in those future batches.
4. **S4 — Prior probability shift P(Y):** Evaluation after changing
   class proportions while preserving the within-class feature
   distribution.

### Selected T11 Test Results

> These values use the earlier T9 PSO run. The final tables (`results/tables/T22_table1_FINAL.csv`, `T22_table2_FINAL.csv`) use the T13 PSO model and take precedence.

The following table reports Macro-F1 from the Notebook experiment.

| Scenario / evaluation | Baseline | Optimized-PSO | Optimized-SA |
|---|---:|---:|---:|
| S0 — Historical baseline | 0.9846 | 0.9823 | 0.9506 |
| S1 region 30 — Old model | 0.6951 | 0.6932 | 0.6785 |
| S1 region 30 — Retrained | 0.9787 | 0.9751 | 0.9704 |
| S2 — Covariate shift P(X) | 0.4352 | 0.4235 | 0.4223 |
| S3 — Future batches 7–10 | 0.4095 | 0.3796 | 0.3945 |
| S3 — Pure historical test | 0.8083 | 0.8043 | 0.7959 |
| S4 — Prior probability shift P(Y) | 0.9876 | 0.9869 | 0.9684 |

Across all 14 evaluation rows, the Baseline achieved the
highest mean Macro-F1 (0.7541), followed by Optimized-PSO
(0.7503) and Optimized-SA (0.7400). Therefore, the PSO
improvement observed during historical validation did not
translate into the best average performance across all
distribution-shift scenarios.

The results show that performance can decrease substantially
under covariate shift and emerging-class conditions. Retraining
on regionally drifted labels improves performance compared with
using the old model in the corresponding S1 scenarios.

For the emerging-class scenario, the held-out Toluene class
cannot be recognized by a classifier that was not trained on it.
Its per-class recall was 0.0 for all three models on the future
batches 7–10 evaluation. This should be interpreted separately
from overall accuracy and Macro-F1.

### T11 Output Files

- `results/tables/T11_scenario_metrics.csv` — overall metrics,
  including accuracy, macro precision, macro recall, Macro-F1,
  and rare-class recall.
- `results/tables/T11_per_class_precision_recall.csv` —
  per-class precision, recall, F1-score, and support.
- `notebooks/member2_scenarios_and_gradient_optimizers.ipynb` —
  experiment implementation and evaluation workflow.
- `models/rf_baseline_S0.joblib` — baseline model.
- `models/rf_optimized_pso_S0.joblib` — PSO model.
- `models/rf_optimized_sa_S0.joblib` — SA model.

The tables include Baseline, Optimized-PSO, and Optimized-SA
across all scenario variants and six classes.

## 17. Preprocessing Tests

Automated preprocessing tests are available in
`tests/test_preprocessing.py`.

The tests verify:
- Acceptance of valid datasets.
- Detection of missing feature values.
- Rejection of invalid class labels.
- StandardScaler fitting on training data only.
- RobustScaler fitting on training data only.
- Rejection of unsupported scaling methods.

Run the tests using:

```bash
python -m pytest -q tests/test_preprocessing.py

```
Latest test result: **6 passed**.
