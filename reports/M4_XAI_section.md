# Member 4: Model Selection, XAI Analysis and Retraining

## 1. Model Selection (T8)

We compared six classifiers on the old data (S0), using all 128 features and the 17 features selected by the GA. We chose the model by validation macro-F1. Precision, recall, training time and per-class recall are in `results/tables/T8_full_comparison.csv`.

| Model | 128 features | 17 GA features |
|---|---|---|
| **Random Forest** | 0.981 | **0.985** |
| XGBoost | 0.984 | 0.975 |
| SVM | 0.977 | 0.976 |
| Logistic Regression | 0.985 | 0.961 |
| kNN | 0.974 | 0.972 |
| MLP | 0.966 | 0.957 |

Random Forest on the 17 GA features gave the best result (historical test macro-F1 = 0.977), so we used it in the rest of the project. It also works well with SHAP, because `TreeExplainer` is exact and fast for trees. The GA used Random Forest to choose the features, which explains why the other models do slightly worse on these 17 features.

## 2. Method (T14–T19)

- **SHAP model:** we used the PSO-optimized Random Forest from T13 (best validation F1 = 0.9811).
- **One model per scenario:** each scenario has its own SHAP model, trained only on its own training data. This fixed a leakage problem in S3, where the old model had already seen Toluene, the "new" class.
- **Out-of-fold SHAP:** for training records, we used 5-fold cross-validation, so no record is explained by a model that was trained on it.
- **Signed SHAP:** we kept the sign of the SHAP values for the predicted class, and compared this with the absolute values used in the first version.
- **XAI dataset:** one row per record, with `record_id`, 17 SHAP columns, `predicted_label` and `target_label`. It is saved in `xai_datasets/signed_PSO/` (columns explained in `xai_datasets/README.md`).
- **Retraining:** we trained a Random Forest on the SHAP values, first with default settings (200 trees) and then tuned with PSO on the S0 validation data.
- **Baselines:** the same Random Forest on the raw 17 GA features, and on hybrid features (17 raw + 17 signed SHAP = 34 columns).
- **Repeats:** everything was repeated with 3 random seeds (42, 123, 777). We report the mean ± standard deviation.

## 3. Results

### Cost of SHAP: 128 vs. 17 features (T14)

Same PSO-optimized model, about 650 S0 test records, median of 3 runs:

| Features | SHAP time | Time per record | Peak memory | SHAP output size | Test macro-F1 |
|---|---|---|---|---|---|
| 128 | 0.53 s | 0.81 ms | 10.1 MB | 3.84 MB | 0.979 |
| 17 (GA) | 1.31 s | 2.01 ms | 6.1 MB | 0.51 MB | 0.974 |

With 17 features, the SHAP output is **87% smaller** and the memory is **40% lower**, with almost the same accuracy (−0.004). The time was **not** lower. The reason is that TreeExplainer's cost depends on the number and depth of the trees' leaves, not directly on the number of features. With `max_features = 0.105`, each split can try only 1–2 of the 17 features (instead of 13 of the 128), so the trees grow deeper and bigger. The main gain of feature selection is therefore smaller and easier-to-read explanations, not speed.

### Stability of the important features (T15)

**Most important features in S0:** S01_EMAi_0.1, S09_EMAi_0.1, S01_absdR, S02_EMAi_0.01, S11_EMAi_0.1.

Each scenario was compared with S0 (each scenario has its own explainer):

| Scenario | Spearman ρ | Top-5 overlap |
|---|---|---|
| Concept drift, random 15 / 30 / 45% | 0.98 / 0.94 / 0.94 | 4 / 4 / 4 |
| Concept drift, region 15 / 30 / 45% | 0.93 / 0.91 / 0.86 | 5 / 5 / 4 |
| P(X) shift (S2) | 0.89 | 5 |
| Emerging class (S3) | 0.58 | 4 |
| P(Y) shift (S4) | 0.88 | 4 |

**Per future batch (direct test of the hypothesis).** The S0 model was explained on each later batch of S2 (the S2 test set holds batches 7–10):

| Batch | Records | Spearman ρ vs. S0 | Top-5 overlap | Macro-F1 |
|---|---|---|---|---|
| S0 test | ~650 | 1.00 | 5 | 0.974 |
| 7 | 2,202 | 0.86 | 5 | 0.593 |
| 8 | 199 | 0.72 | 4 | 0.285 |
| 9 | 254 | 0.62 | 4 | 0.519 |
| 10 | 2,130 | 0.73 | 4 | 0.319 |

The top features stay mostly the same (4–5 of 5 in every batch), but the full ranking becomes less similar over time (ρ from 0.86 to 0.62–0.73), and the performance drops strongly. See `results/figures/T15_stability_by_batch.png`.

### XAI-based model (T18–T19), test macro-F1, mean ± std over 3 seeds

| Scenario | Signed | Signed + PSO | Absolute | Absolute + PSO | Raw 17 GA | Hybrid (raw + SHAP) |
|---|---|---|---|---|---|---|
| S0 (old data) | 0.964 ± .005 | 0.964 ± .008 | 0.960 ± .005 | 0.951 ± .013 | **0.978 ± .000** | 0.969 ± .011 |
| P(X) shift | 0.380 ± .022 | 0.405 ± .021 | 0.362 ± .024 | 0.361 ± .007 | 0.382 ± .023 | **0.445 ± .021** |
| P(Y) shift | 0.962 ± .004 | 0.948 ± .017 | 0.947 ± .009 | 0.903 ± .058 | 0.967 ± .010 | **0.977 ± .002** |
| Emerging class | 0.351 ± .029 | 0.364 ± .007 | 0.355 ± .038 | 0.340 ± .027 | 0.342 ± .010 | **0.391 ± .020** |
| Region drift 15% | 0.949 ± .004 | 0.943 ± .012 | 0.951 ± .009 | 0.938 ± .013 | **0.972 ± .001** | 0.969 ± .006 |
| Region drift 30% | 0.958 ± .008 | 0.938 ± .018 | 0.941 ± .013 | 0.921 ± .038 | **0.976 ± .003** | 0.975 ± .001 |
| Region drift 45% | 0.944 ± .012 | 0.907 ± .017 | 0.933 ± .002 | 0.887 ± .053 | **0.969 ± .003** | 0.968 ± .003 |
| Random drift 15% | 0.771 ± .001 | 0.769 ± .007 | 0.761 ± .006 | 0.753 ± .006 | 0.775 ± .003 | **0.778 ± .005** |
| Random drift 30% | 0.588 ± .005 | 0.573 ± .027 | 0.590 ± .009 | 0.571 ± .022 | 0.591 ± .002 | **0.618 ± .007** |
| Random drift 45% | 0.434 ± .010 | 0.428 ± .015 | 0.411 ± .017 | 0.413 ± .019 | 0.423 ± .007 | **0.466 ± .003** |

(Every seed and the per-class recall are in `results/tables/T19_xai_results_PSO.csv`. The raw vs. hybrid comparison is in `results/tables/T16_hybrid.csv`.)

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

- **SHAP values alone do not beat the raw features.** With 3 seeds, the model trained on SHAP values is similar to or slightly worse than the model trained on the raw 17 features in every scenario.
- **SHAP adds information when combined with the raw features.** The hybrid model is the best under the hardest shifts: P(X) shift (0.445 vs. 0.382 raw, +6%), emerging class (+5%), and random label noise at 30–45% (+3–4%). Under no shift or region drift it is equal to raw.
- **Signed SHAP is slightly better than absolute SHAP** in most scenarios, because the sign shows whether a feature supports or opposes the predicted class.
- **PSO tuning of the XAI classifier did not help on average.** With one seed it looked helpful, but over 3 seeds the gain stays only under P(X) shift and emerging class (+1–2%), and it is negative elsewhere. It was tuned on old data only, so it does not transfer to shifted data.
- **The hypothesis is only partly true.** The top features stay almost the same in every future batch (4–5 of 5), but the full ranking changes over time (ρ = 0.62–0.86), the SHAP values of each record change because of sensor drift, and the performance drops to 0.29–0.59.
- **Feature selection makes XAI cheaper in memory and size, not in time:** 87% smaller SHAP output and 40% less memory, but 2.5× longer, because the trees are deeper.
- **P(Y) shift was handled well** (about 0.96–0.98), because only the class proportions changed.
- **Random concept drift reduces performance** as more labels are flipped.
- **SHAP cannot create a new class.** The model never predicts Toluene in S3, because it never saw it during training. Detecting it as unknown by confidence failed because of drift, but a small number of labeled examples (64) was enough to learn it. The SHAP features did not help here: the original features worked better.

## 5. Limitations

- Only 3 seeds, so differences under about 1% are not reliable.
- The PSO budget was small (8 particles, 5 iterations).
- The SHAP timing was measured on one laptop, so the exact seconds depend on the machine.
- The region-based concept drift results stayed high even at 45% flipping (0.97 with raw features), which needs to be checked in the scenario code.
