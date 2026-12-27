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

### Emerging class: detection and update (T20)

The S3 test set has 7,977 records, and 1,287 of them are Toluene, the class that was never seen in training.

**(i) Detecting Toluene as "unknown".** A record is flagged unknown when the model's highest probability is below a threshold. We set the threshold on validation data so that about 5% of known records are flagged.

| Model | AUROC (new vs known) | Toluene flagged | Known flagged | Open-set macro-F1 |
|---|---|---|---|---|
| XAI classifier (SHAP) | 0.43 | 69% | 79% | 0.18 |
| Random Forest (original features) | 0.54 | 99% | 87% | 0.18 |

Detection did not work. The AUROC is close to 0.5 (random guessing), and most *known* records were also flagged, instead of the expected 5%. The most likely reason is that the S3 test records come from later batches with sensor drift, so the model is unsure about almost everything, not only about Toluene. Confidence alone cannot separate a new class from drift.

**(ii) Adding labeled Toluene examples and retraining.**

| Labeled Toluene added | XAI macro-F1 | XAI Toluene recall | RF macro-F1 | RF Toluene recall |
|---|---|---|---|---|
| 0 | 0.318 | 0.00 | 0.406 | 0.00 |
| 64 (5%) | 0.409 | 0.91 | 0.502 | 0.92 |
| 129 (10%) | 0.438 | 0.96 | 0.532 | 0.97 |
| 257 (20%) | 0.430 | 0.98 | 0.496 | 1.00 |

With only 64 labeled examples, both models recognize more than 90% of Toluene. Macro-F1 stays low, because the known classes are still affected by drift. The Random Forest on the original features is better than the XAI classifier in every case.

## 4. Discussion (T21)

- **Our fixes improved the results.** S0 went from 0.948 (first version) to 0.973.
- **Signed SHAP is better than absolute SHAP** in most scenarios, because the sign shows whether a feature supports or opposes the predicted class.
- **PSO tuning helped a little,** with the biggest gain under P(X) shift (+6%). It was not consistent across scenarios, because it was tuned on old data only.
- **The hypothesis is only partly true.** The important features stay the same under P(X) shift, but the SHAP values of each record change because of sensor drift. That is why the model drops to about 0.42.
- **P(Y) shift was handled well** (about 0.96), because only the class proportions changed.
- **Concept drift reduces performance** as more labels are flipped.
- **SHAP cannot create a new class.** The model never predicts Toluene in S3, because it never saw it during training. Detecting it as unknown by confidence failed because of drift, but a small number of labeled examples (64) was enough to learn it. The SHAP features did not help here: the original features worked better.

## 5. Limitations

- We used one random seed, so small differences (under 1%) may be random.
- The PSO budget was small (8 particles, 5 iterations).
- The region-based concept drift results stayed high even at 45% flipping, which needs to be checked in the scenario code.