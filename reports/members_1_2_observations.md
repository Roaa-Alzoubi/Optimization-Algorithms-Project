- **No shift.** On the historical test window the default RF reaches accuracy 0.988 and the tuned RF (Optimized-PSO) 0.982 (Δ = -0.006); validation macro-F1 changed by +0.0005. Differences of this size are within the noise expected from a 16-record Toluene validation class.

- **P(X) shift (S2).** Accuracy drops from 0.988 to 0.549 (baseline) and from 0.982 to 0.558 (optimized); tuning changes it by +0.008. Macro-F1: 0.435 → 0.445. Toluene recall: 0.000 → 0.000. Hyper-parameter tuning on in-distribution validation data does not remove covariate shift.

- **P(Y) shift (S4).** Because P(X|Y) is unchanged, accuracy stays high (baseline 0.985, optimized 0.982). The rare class (Acetaldehyde, now 4 %) has recall 0.983 (baseline) vs 0.933 (optimized); with only 60 test records this comparison is noisy.

- **Concept drift (S1, region 30 %).** The old model scores 0.681 on the new concept; retraining on the drifted labels restores 0.977, because the new rule is a deterministic function of X inside a region and is learnable once labels are available. Random flips (label noise) cannot be recovered this way (see Section 8.2).

- **Emerging class (S3).** A closed-set RF cannot output Toluene: recall = 0.000; accuracy 0.446 (baseline) / 0.438 (optimized) on batches 7-10 and 0.960 on the drift-free pure test. Tuning cannot create a class the model has never seen; unknown detection or a model update is required (Member 3).

- **Computational cost.** One default RF fit takes 2.2s and the tuned RF 2.1s; the PSO search used 145s and SA 112s for 36 evaluations each — a one-off cost that bought no measurable robustness on S2 here.

- **Gradient optimizers (logistic regression).** GD: best setting `lr=0.2689 (8.0/L)` did not reach the strict tolerance (final loss gap 0.005; 195 passes to the loose 0.05 tolerance); Newton: best setting `damping=1.0` reached the strict tolerance in 6 passes (1.18s); SGD: best setting `lr=0.0336 (1.0/L), batch=16` did not reach the strict tolerance (final loss gap 0.026; 14 passes to the loose 0.05 tolerance).

- **MLP optimizers.** Adam: lr=0.01, validation macro-F1=0.980, historical test macro-F1=0.974, S2 macro-F1=0.622; RMSprop: lr=0.001, validation macro-F1=0.979, historical test macro-F1=0.978, S2 macro-F1=0.566; SGD: lr=0.01, validation macro-F1=0.972, historical test macro-F1=0.973, S2 macro-F1=0.557. Best validation result: Adam; best historical-test result (reported only, not used for selection): RMSprop. The difference illustrates why optimizer selection must use validation data and why shift robustness must be evaluated separately.