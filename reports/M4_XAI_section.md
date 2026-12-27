# Member 4: Model Selection, XAI Analysis and Retraining

## 1. Model Selection (T8)

We compared five classifiers on the old data (S0), using all 128 features and the 17 features selected by the GA. We chose the model by validation macro-F1.

| Model | 128 features | 17 GA features |
|---|---|---|
| **Random Forest** | 0.981 | **0.985** |
| XGBoost | 0.984 | 0.975 |
| SVM | 0.977 | 0.976 |
| Logistic Regression | 0.985 | 0.961 |
| MLP | 0.966 | 0.957 |

Random Forest on the 17 GA features gave the best result, so we used it in the rest of the project. It also works well with SHAP (`TreeExplainer` is fast and exact). The GA used Random Forest to choose the features, which explains why the other models do slightly worse on these 17 features.

## 2. Method (T14–T19)

- **SHAP model:** we used the PSO-optimized Random Forest from T13 (best validation F1 = 0.9811).
- **One model per scenario:** each scenario has its own SHAP model, trained only on its own training data. This fixed a leakage problem in S3, where the old model had already seen Toluene, the "new" class.
- **Out-of-fold SHAP:** for training records, we used 5-fold cross-validation, so no record is explained by a model that was trained on it.
- **Signed SHAP:** we kept the sign of the SHAP values for the predicted class, and compared this with the absolute values used in the first version.
- **XAI dataset:** one row per record, with `record_id`, 17 SHAP columns and the label. It is saved in `xai_datasets/signed_PSO/`.
- **Retraining:** we trained a Random Forest on the SHAP values, first with default settings and then tuned with PSO on the S0 validation data.

## 3. Results

**Most important features (T15):** S01_EMAi_0.1, S02_EMAi_0.01, S09_EMAi_0.1, S01_absdR, S07_absdR.

Under P(X) shift, the ranking of features stayed almost the same as in S0 (Spearman ρ = 0.97, same top-5 features). It was also close for S3 (ρ = 0.94) and S4 (ρ = 0.99).

**XAI-based model (macro-F1 on test):**

| Scenario | Signed | Signed + PSO | Absolute | Absolute + PSO |
|---|---|---|---|---|
| S0 (old data) | 0.967 | **0.973** | 0.961 | 0.958 |
| P(X) shift | 0.355 | **0.417** | 0.369 | 0.362 |
| P(Y) shift | **0.966** | 0.956 | 0.948 | 0.950 |
| Emerging class | 0.318 | 0.357 | **0.380** | 0.369 |
| Concept drift 15% | 0.770 | **0.777** | 0.768 | 0.759 |
| Concept drift 30% | 0.584 | **0.602** | 0.592 | 0.597 |
| Concept drift 45% | **0.443** | 0.441 | 0.400 | 0.416 |

(Concept drift = random label flipping. Per-class recall is in `results/tables/T19_xai_results_PSO.csv`.)

## 4. Discussion (T21)

- **Our fixes improved the results.** S0 went from 0.948 (first version) to 0.973.
- **Signed SHAP is better than absolute SHAP** in most scenarios, because the sign shows whether a feature supports or opposes the predicted class.
- **PSO tuning helped a little,** with the biggest gain under P(X) shift (+6%). It was not consistent across scenarios, because it was tuned on old data only.
- **The hypothesis is only partly true.** The important features stay the same under P(X) shift, but the SHAP values of each record change because of sensor drift. That is why the model drops to about 0.42.
- **P(Y) shift was handled well** (about 0.96), because only the class proportions changed.
- **Concept drift reduces performance** as more labels are flipped.
- **SHAP cannot create a new class.** The model never predicts Toluene in S3, because it never saw it during training. We would need an unknown-class detector, or new labeled data.

## 5. Limitations

- We used one random seed, so small differences (under 1%) may be random.
- The PSO budget was small (8 particles, 5 iterations).
- The region-based concept drift results stayed high even at 45% flipping, which needs to be checked in the scenario code.