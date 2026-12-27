# PROGRESS & HANDOVER: Optimization Algorithms Project (Fall 2026)
**Team Members (M3 & M5):**
- Abdalluh Majdi Al-Khasawneh (ID: 177406 | GitHub: `@3bllg`)
- Mohammad Mosleh Freaht (ID: 179770)

---

## 1. Executive Summary & Deliverables Completed (تم إنجازه بالكامل)

### Member 3 Tasks (Feature Selection & Fair HPO):
- **T6 (Binary GA Feature Selection):**
  - تم تنفيذ 128-bit Binary GA (`pop_size=24`, `generations=15`, uniform crossover `0.8`, bit-flip mutation `1/128`, elitism=2) مع fitness function بدقة: `Fitness = val_macro_F1 - 0.05 * (k / 128)`.
  - **النتيجة:** تقليص عدد الميزات من **128 إلى 17 ميزة فقط** (نسبة تخفيض **86.72%**) مع الحفاظ على الأداء ورفعه من `0.9806` إلى `0.9850` (`val macro-F1`).
  - **الملفات المنتجة:**
    - `src/models/ga_feature_selection.py`
    - `results/tables/ga_selected_features.json` (متوافق 100% مع `common.load_selected_features()`)
    - `results/tables/T6_ga_fs_history.csv`
    - `results/figures/fig_T6_ga_fs_convergence.png`

- **T7 (Selected Features Dataset & Analysis):**
  - تم بناء وحفظ مصفوفات الميزات المختارة مع التوزيع على الـ 16 sensors والـ feature types.
  - **الملفات المنتجة:**
    - `data/processed/selected_features_dataset.npz`
    - `results/tables/T7_selected_features_list.csv`
    - `results/tables/T7_sensor_breakdown.csv`
    - `results/tables/T7_feature_selection_summary.csv`

- **T13 (Fair HPO Comparison: GA vs PSO vs SA):**
  - تم إجراء مقارنة عادلة وصارمة على نفس فضاء البحث (`hpo.py`) وميزانية موحدة (`BUDGET = 36` تقييم) عبر **3 seeds مختلفة** (`42, 123, 777`).
  - **النتائج الإحصائية (Mean ± Std):**
    - **PSO:** `val_macro_f1 = 0.9808 ± 0.0003` | `test_macro_f1 = 0.9756 ± 0.0029` | Search Time = `13.31s ± 1.70s` (الأعلى استقراراً).
    - **GA:** `val_macro_f1 = 0.9802 ± 0.0012` | `test_macro_f1 = 0.9742 ± 0.0037` | Search Time = `8.56s ± 2.56s` (الأسرع زمناً).
    - **SA:** `val_macro_f1 = 0.9784 ± 0.0028` | `test_macro_f1 = 0.9726 ± 0.0034` | Search Time = `10.25s ± 3.36s`.
  - **الملفات المنتجة:**
    - `src/models/hpo_comparison_t13.py`
    - `results/tables/T13_hpo_fair_comparison_runs.csv`
    - `results/tables/T13_hpo_fair_comparison_summary.csv`
    - `results/tables/T13_hpo_best_models.json`
    - `results/figures/fig_T13_hpo_convergence_stability.png`

---

### Member 5 Tasks (Emerging Class, Unified Evaluation & Benchmarking):
- **Task 5 / S3 (Emerging Class Adaptation):**
  - تم تنفيذ خطوتين للكشف والتحديث وفق المتطلبات مع تتبع نتائج كل موديل بدقة:
    1. **Unknown Detection (عتبة معايرة على val):**
       - **Baseline (128):** حقق `unknown_auroc = 0.9812` على `test_pure` و `0.6548` على `test`.
       - **Optimized HPO (128):** حقق `unknown_auroc = 0.9844` على `test_pure` و `0.6507` على `test`.
       - **ملاحظة تفسيرية:** انخفاض الـ `Accuracy` في مرحلة `2_unknown_detector` على `test` (مثلاً من `0.4458` إلى `0.2357` لـ Baseline) يعود لـ `P(X)` drift الذي قلل ثقة النموذج، مما أدى لتصنيف `5,962 / 6,690` (`89.1%`) من العينات المعروفة كـ `unknown` (`false positives`).
    2. **Adapt Updating (إعادة التدريب بإدخال أمثلة adapt):**
       - **عزل الصنف الجديد (`adapt_newclass`):** ارتفع الـ `Accuracy` على `test` إلى `0.5147` (Baseline) و `0.5181` (Optimized)، وارتفع `emerging_recall` من `0.0` إلى `0.5649` و `0.5253`.
       - **التحديث الكامل (`adapt` batches 4–6):** ارتفع الـ `Accuracy` على `test` إلى `0.6026` و `0.6081`، و `emerging_recall` إلى `0.4390` و `0.4747` (يعكس الجمع بين تعلم الصنف الجديد والتأقلم مع drift).
  - **الملف المنتج:** `results/tables/M5_S3_emerging_evaluation.csv`.

- **Task 11 & Unified Evaluation across all 4 scenarios:**
  - تم تقييم النماذج الأربعة:
    1. Baseline (All 128)
    2. Optimized HPO (All 128)
    3. GA-FS Baseline (17 features)
    4. GA-FS + Optimized HPO (17 features)
  - عبر جميع السيناريوهات (`S0_baseline`, `S2_px`, `S4_py`, `S3_emerging`, `S1_region_15/30/45`, `S1_random_15/30/45`) مع استخراج `per-class precision/recall`.
  - **الملفات المنتجة:**
    - `src/models/m5_unified_eval_v2.py`
    - `results/tables/M5_unified_all_scenarios.csv`
    - `results/tables/M5_per_class_precision_recall.csv`
    - `results/figures/fig_M5_scenario_comparison.png`

- **Task 18–24 (XAI Retrained, Optimized, Concept Drift SHAP & Final Report):**
  - تم تشغيل `src/models/xai_pipeline_tasks18_22.py --clean-s1-s3` بنجاح (باستخدام بيانات M4 لـ `S0, S2, S4` وتوليد SHAP نظيف بدون leakage لـ `S1_*` و `S3_emerging` في `xai_datasets/m5_clean_shap/`).
  - **الملفات المنتجة:**
    - `results/tables/T22_xai_models_evaluation.csv` & `results/tables/T22_xai_per_class.csv`
    - `results/tables/T22_xai_S3_emerging.csv` (تقييم مرحلتين على XAI)
    - `results/tables/T22_full_4models.csv` (الجدول الكامل بـ 4 صفوف: Baseline, Optimized, XAI-retrained, XAI-optimized)
    - `results/tables/M5_S1_concept_drift_shap.csv` (تحليل Spearman rank correlation قبل/بعد قلب الـ labels: انخفاض من `0.8995` إلى `0.8039` في `S1_region`)
    - `reports/final_report_m3_m5.md` & `reports/final_report.md` & `reports/final_report.docx` (التقرير الموحّد الشامل الأقسام 1–6 مع أرقام تلقائية من الجداول).
    - `results/tables/FINAL_table1.csv`, `FINAL_table2_scenarios.csv`, `FINAL_with_ci.csv`, `FINAL_emerging.csv`, `FINAL_cost.csv` (مولّدة عبر `src/make_final_tables.py`).
    - `results/tables/T6_ga_fs_seeds.csv` (5 seeds + Jaccard), `T6_lambda.csv`, `T6_time_aware.csv`, `T7_fs_baselines.csv`, `T13_drift_eval.csv`, `emerging_detectors.csv` (kNN, Mahalanobis, Isolation Forest عبر `src/models/m3_extensions.py`).

---

## 2. جدول النتائج الشامل للسيناريوهات الأساسية (Macro-F1 Summary)

| Scenario | Baseline (128) | Optimized HPO (128) | GA-FS (17 features) | GA-FS + Opt (17) |
|---|:---:|:---:|:---:|:---:|
| **S0 (Historical Baseline)** | 0.9846 | 0.9787 | 0.9773 | 0.9739 |
| **S2 (Covariate Shift P(X))** | 0.4352 | **0.4454** | 0.3712 | 0.3754 |
| **S4 (Label Shift P(Y))** | 0.9799 | 0.9719 | 0.9764 | 0.9748 |
| **S3 (Emerging Class - Closed)** | 0.4095 | 0.4006 | 0.3399 | 0.3543 |
| **S3 (Emerging Class - Adapt Updated)**| 0.5617 | **0.5675** | 0.4506 | 0.4576 |
| **S1 (Concept Drift 30% - Old Model)**| 0.6951 | 0.6904 | 0.6874 | 0.6841 |
| **S1 (Concept Drift 30% - Retrained)**| **0.9787** | 0.9751 | 0.9738 | 0.9754 |

---

## 3. الحالة الراهنة وشغل باقي الفريق
1. **شغل Member 1 & 2:** مدموج مسبقاً على `main` ولم يتم لمسه نهائياً.
2. **شغل Member 3 & 5 (أنتم):** منجز بالكامل ومختبر على فرع محلي `m3-m5-work` وجاهز للرفع (`push`) أو الدمج بدون أي تعارض.
3. **شغل Member 4 (XAI/SHAP):** مكتمل ومدمج على `main` (T8، T14–T20). التفاصيل في `reports/M4_XAI_section.md`، وجداول `T8_full_comparison.csv` و`T14_shap_cost.csv` و`T15_stability_by_batch.csv` و`T16_hybrid.csv` و`T19_xai_results_PSO*` و`T20_*.csv`، والتوحيد مع تقرير M5 في `reports/final_report.md` القسم 7.
