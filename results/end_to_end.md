# Experiment 3: anomaly detection on tracker output (person level, subtlety 0.5)

| condition | training | AUROC | TPR@1%FPR | TPR@5%FPR | people tracked |
|---|---|---|---|---|---|
| no tracker (oracle) | full | 0.999 ± 0.000 | 0.986 ± 0.002 | 1.000 ± 0.000 | 1.00 |
| clean | full | 0.982 ± 0.004 | 0.538 ± 0.104 | 0.893 ± 0.030 | 0.98 |
| clean | crops | 0.987 ± 0.005 | 0.568 ± 0.152 | 0.947 ± 0.045 | 0.98 |
| clean | tracked | 0.992 ± 0.003 | 0.744 ± 0.047 | 0.973 ± 0.022 | 0.98 |
| clean | tracked, OC-SVM only | 0.993 ± 0.004 | 0.851 ± 0.090 | 0.991 ± 0.004 | 0.98 |
| moderate | full | 0.961 ± 0.009 | 0.467 ± 0.009 | 0.752 ± 0.021 | 0.96 |
| moderate | crops | 0.963 ± 0.009 | 0.486 ± 0.034 | 0.746 ± 0.045 | 0.96 |
| moderate | tracked | 0.991 ± 0.002 | 0.773 ± 0.088 | 0.978 ± 0.000 | 0.96 |
| moderate | tracked, OC-SVM only | 0.990 ± 0.000 | 0.833 ± 0.077 | 0.980 ± 0.003 | 0.96 |
| very hard | full | 0.853 ± 0.013 | 0.311 ± 0.018 | 0.411 ± 0.023 | 0.93 |
| very hard | crops | 0.908 ± 0.011 | 0.313 ± 0.021 | 0.441 ± 0.012 | 0.93 |
| very hard | tracked | 0.970 ± 0.005 | 0.406 ± 0.090 | 0.844 ± 0.061 | 0.93 |
| very hard | tracked, OC-SVM only | 0.972 ± 0.001 | 0.572 ± 0.077 | 0.899 ± 0.010 | 0.93 |
