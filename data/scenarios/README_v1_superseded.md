# Scenario files: which ones are current

**Current (data version v2, used by the whole final pipeline):**
`scenarios.npz` + `scenarios_meta.json` (S0-S4), `scenarios_freeze.json` (SHA-256 of the canonical files),
`scenarios_extra.npz` + `scenarios_extra_meta.json` (controlled scenarios S2b/S2c).

**Superseded (version v1, first scenario draft; batches 1-5 vs 6-10):**
`historical_batches_1_5.csv`, `future_batches_6_10.csv`, `px_shift_historical.csv`, `px_shift_future.csv`,
`../../reports/scenarios/*.csv`, `../../src/scenarios/create_temporal_split.py`.

Nothing in the final pipeline (`src/common.py`, `src/hpo.py`, `src/models/m5_unified_eval_v2.py`,
`src/models/xai_pipeline_tasks18_22.py`, the notebooks) reads the v1 files. Only the old data/modeling pipeline
(`src/models_split.py`, `src/models/unified_evaluation.py`) still does. They can be deleted (they stay in the git history)
together with that old pipeline once Member 1 confirms.
