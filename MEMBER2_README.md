# Member 2: scenarios (T5), gradient optimizers (T12-13), P(X) / P(Y) evaluation

Run order: `notebooks/member2_scenarios_and_gradient_optimizers.ipynb`, then `notebooks/member2_final_upgrades.ipynb`, then `python src/build_final_report.py`.

| Topic | Canonical files |
|---|---|
| Scenarios | `data/scenarios/scenarios.npz`, `scenarios_extra.npz`, `results/tables/T5_*.csv` |
| Gradient optimizers (200 data passes each) | `results/tables/T12_*.csv`, `T13_params_table.csv`, `results/figures/fig09-fig11` |
| Final tables | `results/tables/T22_table1_FINAL.csv`, `T22_table2_FINAL.csv`, `FINAL_m2_scenario_ci.csv` |
| Controlled shift | `results/tables/S2b_*.csv`, `S2c_*.csv` |
| Report text | `reports/member2_section.md` (appended to the final report by the build script) |

"Optimized" in the final tables means the PSO model of the T13 comparison. Tables in `README.md` labelled "Notebook experiment" use the earlier T9 PSO run, so their numbers differ.
