## Section 8: Gradient Optimizers and the P(X) / P(Y) Scenarios (Member 2, Tasks 5, 12, 13)
### 8.1 GD, SGD and Newton on multinomial logistic regression
All three were written in NumPy and use the same data, loss (cross-entropy with L2 = 0.001), zero initialisation and a budget of 200 data passes. Gradient and Hessian were checked against finite differences. Learning rates are multiples of 1/L, where L bounds the curvature: GD 0.5 to 64; SGD 0.05 to 8 with batch 16, 64, 256 and 5 seeds; Newton damping 1, 0.5, 0.1 and line search. The best setting per method is the one with the smallest final gap to the reference optimum f*.

| Method | Best setting | Final loss gap | Passes to 1e-3 | Seconds (200 passes) | Val macro-F1 | Test macro-F1 | Test accuracy | Test F1 std | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| GD | lr=1.0757 (32.0/L) | 0.01003 | not reached | 0.14 | 0.976 | 0.967 | 0.98 | 0.0 | 1 |
| Newton | damping=1.0 | 0.00000 | 6 | 0.49 | 0.973 | 0.974 | 0.988 | 0.0 | 1 |
| SGD | lr=0.0336 (1.0/L), batch=16 | 0.00086 | 147 | 0.55 | 0.974 | 0.973 | 0.987 | 0.0031 | 5 |

![Loss gap against data passes](results/figures/fig09_gradient_convergence.png)

Newton reached the strict tolerance in the fewest passes and reached the optimum, at the price of building a 774 x 774 Hessian in every pass. SGD also reached the tolerance, but needed many more passes. GD did not reach it with any tested step. Its step of 32/L ends with the smallest gap but oscillates strongly, while 16/L is smooth and ends at 0.022, so 32/L is close to the stability limit. Test macro-F1 differences are small on 655 records, so a lower training loss should not be read as better generalisation. All settings are in T12_gradient_methods_all_settings.csv.

### 8.2 SGD, Adam and RMSprop on a small MLP (128-64-6)
Batch 64, 40 epochs, 10 seeds; learning rate chosen from 0.001 and 0.01 by validation macro-F1.

| Optimizer | lr | Val macro-F1 | Test macro-F1 | Epochs to 0.95 | Seconds |
|---|---|---|---|---|---|
| RMSprop | 0.001 | 0.978 ± 0.005 | 0.976 ± 0.006 | 3.3 | 0.21 |
| Adam | 0.01 | 0.977 ± 0.008 | 0.971 ± 0.010 | 1.9 | 0.26 |
| SGD | 0.01 | 0.974 ± 0.004 | 0.978 ± 0.004 | 2.6 | 0.17 |

The validation differences are about the size of the seed-to-seed spread, so no optimizer is a clear winner.

### 8.3 P(X) and P(Y): class shares, precision and recall
Confidence intervals for these scenarios are in Section 1b. Class shares, precision (P) and recall (R) of the baseline:

| Class | S0_baseline share | S0_baseline P / R | S2_px share | S2_px P / R | S4_py share | S4_py P / R |
|---|---|---|---|---|---|---|
| Ethanol | 0.189 | 0.99 / 0.98 | 0.189 | 0.43 / 0.71 | 0.450 | 1.00 / 0.98 |
| Ethylene | 0.281 | 0.98 / 1.00 | 0.282 | 0.76 / 0.61 | 0.080 | 0.90 / 1.00 |
| Ammonia | 0.122 | 0.99 / 1.00 | 0.122 | 0.32 / 0.54 | 0.300 | 1.00 / 1.00 |
| Acetaldehyde | 0.116 | 1.00 / 0.96 | 0.116 | 0.42 / 0.30 | 0.040 | 1.00 / 1.00 |
| Acetone | 0.267 | 0.99 / 0.99 | 0.268 | 0.84 / 0.53 | 0.100 | 1.00 / 0.99 |
| Toluene | 0.024 | 0.94 / 1.00 | 0.024 | 0.00 / 0.00 | 0.030 | 1.00 / 1.00 |

In S2 the class shares match the historical ones, yet accuracy falls sharply and Toluene recall is zero; PSO tuning on historical validation data does not remove this. S2 uses real later batches, so it also changes P(X|Y) and is not a pure covariate shift. In S4 the shares change while P(X|Y) is preserved and performance stays high. S4 is resampled from the historical test split, so it has few unique records and is a simulation, not a later time period.

### 8.4 Controlled covariate shift
The S2b and S2c tables are in Section 1b.

![Controlled covariate shift](results/figures/fig_S2b_S2c_controlled_shift.png)

A shift that stays inside the training support (S2b) does not lower macro-F1 here. A translation that leaves the support (S2c) does, and the 17-feature GA subset is hurt the most.

### 8.5 Limitations
S1 and S4 are built from historical-period records to isolate one kind of shift, so they are not later unseen records. The XAI old-model rows for S1 in Section 5 use SHAP values produced by a model trained on the drifted labels, so they should not be read as old-model results.
