- **No shift.** Baseline accuracy 0.988, macro-F1 0.985, rare-class recall 1.000; optimized 0.982, 0.979, 1.000.

- **P(X) shift (S2).** Baseline accuracy 0.549, macro-F1 0.435, rare-class recall 0.000; optimized 0.558, 0.445, 0.000.

- **P(Y) shift (S4).** Baseline accuracy 0.989, macro-F1 0.988, rare-class recall 1.000; optimized 0.988, 0.985, 0.983.

- **S4 caveat.** The test set has 1500 rows but only 441 unique records (41 unique rare-class records); confidence intervals are bootstrapped over unique records, and a recall of 1.000 on so few records is not proof of perfect recall.

- **S2 caveat.** Sensor drift also changes P(X|Y), so S2 is not a pure covariate shift. S2b and S2c are the controlled versions.