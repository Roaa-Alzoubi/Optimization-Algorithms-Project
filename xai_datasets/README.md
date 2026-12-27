# XAI datasets (T16–T17)

## Official tables: `signed_PSO/`

These are the tables used in the report. They are made by `src/models/m4_signed_shap_t14.py`.

File name: `signed_PSO/<scenario>_<split>_shap_signed.csv`
- `<scenario>`: `S0_baseline`, `S1_random_{15,30,45}`, `S1_region_{15,30,45}`, `S2_px`, `S3_emerging`, `S4_py`
- `<split>`: `train`, `val`, `test`

| Column | Meaning |
|---|---|
| `record_id` | Position of the record in that scenario's split (0, 1, 2, …). It matches the row order of `common.get_scenario(...)["X_<split>"]`. |
| `shap_<feature>` (17 columns) | Signed SHAP value of each of the 17 GA-selected features, for the **predicted** class. A positive value pushes toward that class, a negative value pushes against it. |
| `predicted_label` | Class predicted by the explainer model. |
| `target_label` | True class (0 Ethanol, 1 Ethylene, 2 Ammonia, 3 Acetaldehyde, 4 Acetone, 5 Toluene). |

How the tables are made:
- **Explainer:** PSO-optimized Random Forest from T13 (best validation macro-F1 = 0.9811).
- **One explainer per scenario,** fitted only on that scenario's training split. As a result, there is no leakage of the unseen class (Toluene) in `S3_emerging`, and the concept-drift scenarios are explained by a model trained on their flipped labels.
- **`train` rows are out-of-fold:** 5-fold cross-fitting, so each training record is explained by a model that did not see it. `val` and `test` rows are explained by the model trained on the whole training split.

## First-version tables (legacy): `<scenario>_<split>_shap.csv` in this folder

Made by `python src/models/xai_pipeline_tasks18_22.py --generate-shap`, with one RF-200 trained on S0 for all scenarios and in-sample SHAP for the training records.

The columns are `shap_<feature>` (mean |SHAP| over the 6 classes, so all values are positive) and `target_label`. There is no `record_id`.

These tables are kept only because `xai_pipeline_tasks18_22.py` reads them and for comparison in the report. **Do not use them for new results.**
