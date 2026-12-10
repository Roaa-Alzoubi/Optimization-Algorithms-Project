# Member 2 contribution (add-on package)

Only NEW files; nothing here overwrites existing project files (README.md is intentionally not included).

- notebooks/member2_scenarios_and_gradient_optimizers.ipynb : full notebook (Sections 4-6 scenarios T5, Section 9 GD/SGD/Newton + SGD/Adam/RMSprop T12-13, Section 10 P(X)/P(Y) evaluation)
- results/tables/ : T5_*.csv (scenario evidence), T12_*.csv (gradient optimizers), T22_table2_scenario_specific.csv, deliverables_map_members_1_2.csv
- results/figures/ : fig02-fig07 (shift evidence/scenarios), fig09-fig11 (optimizers)
- reports/members_1_2_observations.md
- src/common.py, src/hpo.py : helper modules required by the notebook
- data/scenarios/scenarios.npz + scenarios_meta.json : generated scenario index files
