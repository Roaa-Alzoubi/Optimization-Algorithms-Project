# Member 2 contribution (add-on package)

Only NEW files; nothing here overwrites existing project files (README.md is intentionally not included).

- notebooks/member2_scenarios_and_gradient_optimizers.ipynb : full notebook (Sections 4-6 scenarios T5, Section 9 GD/SGD/Newton + SGD/Adam/RMSprop T12-13, Section 10 P(X)/P(Y) evaluation)
- results/tables/ : T5_*.csv (scenario evidence), T12_*.csv (gradient optimizers), T22_table2_scenario_specific.csv, deliverables_map_members_1_2.csv
- results/figures/ : fig02-fig07 (shift evidence/scenarios), fig09-fig11 (optimizers)
- reports/members_1_2_observations.md
- src/common.py, src/hpo.py : helper modules required by the notebook
- data/scenarios/scenarios.npz + scenarios_meta.json : generated scenario index files

## Final upgrades (added after the review)
Notebook: `notebooks/member2_final_upgrades.ipynb` (run it after the main notebook; every file below is produced by it, fixed seeds, backups of replaced files in `backups/member2_final/`).

| What | File(s) |
|---|---|
| S1 labels verified against `scenarios.npz` (0 records differ) and hashed | `data/scenarios/scenarios_freeze.json`, `results/tables/T5_S1_recompute_diff.csv` |
| One final Table 1 and scenario Table 2 (Baseline / Optimized / XAI retrained / XAI optimized), bootstrap 95% CIs for the two non-XAI models | `results/tables/T22_table1_FINAL.csv`, `T22_table2_FINAL.csv`, `FINAL_m2_scenario_ci.csv` |
| Multi-seed stability (5 seeds) for S4 and S1-random | `results/tables/T5_S4_seeds*.csv`, `T5_S1_random_seeds*.csv` |
| Optimizer parameter ranges and selected values (T13), built from the result files and source code | `results/tables/T13_params_table.csv` |
| Controlled covariate-shift scenarios S2b (selection, support preserved, P(Y\|X) unchanged by construction) and S2c (translation, leaves the training support) | `results/tables/S2b_*.csv`, `S2c_*.csv`, `results/figures/fig_S2b_S2c_controlled_shift.png`, `data/scenarios/scenarios_extra*.{npz,json}` |

**Definition of "Optimized" used in every final table:** the PSO model of the fair T13 comparison (`T13_hpo_best_models.json`), the same one used by Member 5. The older `T9_best_params.json` is a different PSO run; it explains the former S2 discrepancy (0.4235 vs 0.4454).

`T22_table1_FINAL.csv` / `T22_table2_FINAL.csv` supersede `T22_table1_original_vs_optimized.csv` / `T22_table2_scenario_specific.csv` (those have empty XAI rows and the older Optimized definition).
Superseded v1 scenario files are listed in `data/scenarios/README_v1_superseded.md`.

