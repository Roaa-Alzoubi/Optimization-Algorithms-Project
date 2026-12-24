- **No shift.** On the historical test window the default RF reaches accuracy 0.988 and the tuned RF (Optimized-PSO) 0.985 (Δ = -0.003); validation macro-F1 changed by +0.0016. Differences of this size are within the noise expected from a 16-record Toluene validation class.

- **P(X) shift (S2).** Accuracy drops from 0.988 to 0.549 (baseline) and from 0.985 to 0.539 (optimized); tuning changes it by -0.010. Macro-F1: 0.435 → 0.423. Toluene recall: 0.000 → 0.000. Hyper-parameter tuning on in-distribution validation data does not remove covariate shift.

- **P(Y) shift (S4).** Because P(X|Y) is unchanged, accuracy stays high (baseline 0.989, optimized 0.989). The rare class (Acetaldehyde, now 4 %) has recall 1.000 (baseline) vs 1.000 (optimized); with only 60 test records this comparison is noisy.

- **Concept drift (S1, region 30 %).** The old model scores 0.681 on the new concept; retraining on the drifted labels restores 0.977, because the new rule is a deterministic function of X inside a region and is learnable once labels are available. Random flips (label noise) cannot be recovered this way (see Section 8.2).

- **Emerging class (S3).** A closed-set RF cannot output Toluene: recall = 0.000; accuracy 0.446 (baseline) / 0.422 (optimized) on batches 7-10 and 0.960 on the drift-free pure test. Tuning cannot create a class the model has never seen; unknown detection or a model update is required (Member 3).

- **Computational cost.** One default RF fit takes 1.5s and the tuned RF 1.7s; the PSO search used 82s and SA 59s for 36 evaluations each — a one-off cost that bought no measurable robustness on S2 here.

- **Gradient optimizers (logistic regression).** GD: best setting `lr=0.2689 (8.0/L)` did not reach the strict tolerance (final loss gap 0.005; 195 passes to the loose 0.05 tolerance); Newton: best setting `damping=1.0` reached the strict tolerance in 6 passes (0.45s); SGD: best setting `lr=0.0336 (1.0/L), batch=16` did not reach the strict tolerance (final loss gap 0.026; 14 passes to the loose 0.05 tolerance).

- **MLP optimizers.** RMSprop: lr=0.001, validation macro-F1=0.978, historical test macro-F1=0.976, S2 macro-F1=0.565; Adam: lr=0.01, validation macro-F1=0.977, historical test macro-F1=0.971, S2 macro-F1=0.589; SGD: lr=0.01, validation macro-F1=0.974, historical test macro-F1=0.978, S2 macro-F1=0.564. Best validation result: RMSprop; best historical-test result (reported only, not used for selection): SGD. The difference illustrates why optimizer selection must use validation data and why shift robustness must be evaluated separately.